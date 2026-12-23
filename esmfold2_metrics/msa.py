"""MSA search for VHH-target inputs, following the OpenDDE set-up in ab-develop.

Binder (VHH) chains are searched only with a local MMseqs2 database (SAbDab-nano).
Target chains are searched with the public ColabFold MMseqs2 server. Only target
sequences are sent to that server. Never send a binder sequence to it.

Every MSA is written as an A3M file with the query as the first record. ESMFold2
pairs rows between chains only when the headers contain `key=<taxonomy id>`.
Our headers have no such key, so all rows are unpaired. For unpaired rows,
`construct_paired_msa` (esm/models/esmfold2/paired_msa.py) puts the k-th hit of
each chain into row k, side by side, and marks them as unpaired. A chain that
has no k-th hit gets gaps in that row. Total depth is the depth of the deepest
chain, not the sum. Checked on 2026-12-23 with a 5-row VHH MSA and a 3-row target MSA.
"""

import json
import logging
import os
import random
import re
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import requests

from esm.utils.msa import MSA
from esmfold2_metrics.naming import target_fingerprint

logger = logging.getLogger(__name__)

COLABFOLD_URL = os.getenv("MMSEQS_SERVICE_HOST_URL", "https://api.colabfold.com")


def _query_of(record_sequence: str) -> str:
    """Aligned query residues of an A3M row: drop lowercase insertions and gaps."""
    return re.sub(r"[a-z\-.]", "", record_sequence).upper()


def write_query_first_a3m(a3m_text: str, query: str, path: Path) -> None:
    """Write an A3M whose first record is the query, under the header `>query`.

    NUL characters (written by `mmseqs result2msa`) are removed. If the first
    record is not the query, the query is added as a new first record. Without
    the query as row 0, ESMFold2 would read the wrong sequence as the query.
    """
    records, header = [], None
    for line in a3m_text.replace("\x00", "").splitlines():
        if line.startswith(">"):
            header = line
            records.append([header, ""])
        elif line.strip() and records:
            records[-1][1] += line.strip()
    if records and _query_of(records[0][1]) == query.upper():
        records[0][0] = ">query"
    else:
        records.insert(0, [">query", query])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(f"{h}\n{s}\n" for h, s in records))


def build_vhh_msa(
    sequence: str,
    name: str,
    out_dir: Path,
    sabdab_db: str,
    sensitivity: float = 7.5,
    max_seqs: int = 5000,
    threads: int = 4,
) -> Path:
    """Search one VHH against the local SAbDab-nano MMseqs2 database.

    Same commands and settings as OpenDDE's `build_vhh_msa`. Returns the path of
    `<out_dir>/<name>/non_pairing.a3m`. Runs entirely on this machine.
    """
    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "query.fasta").write_text(f">{name}\n{sequence}\n")
        run = lambda cmd: subprocess.run(cmd, check=True)  # noqa: E731
        run(
            [
                "mmseqs",
                "createdb",
                str(tmp / "query.fasta"),
                str(tmp / "queryDB"),
                "-v",
                "1",
            ]
        )
        run(
            ["mmseqs", "search", str(tmp / "queryDB"), sabdab_db, str(tmp / "resultDB"),
             str(tmp / "search_tmp"), "-s", str(sensitivity), "--max-seqs", str(max_seqs),
             "--threads", str(threads), "-a", "-v", "1"]
        )  # fmt: skip
        run(
            ["mmseqs", "result2msa", str(tmp / "queryDB"), sabdab_db, str(tmp / "resultDB"),
             str(tmp / "msa.a3m"), "--msa-format-mode", "5", "-v", "1"]
        )  # fmt: skip
        raw = (tmp / "msa.a3m").read_text()
    path = out / "non_pairing.a3m"
    write_query_first_a3m(raw, sequence, path)
    return path


def _colabfold_search(seqs: list[str], work_dir: Path, host_url: str) -> list[str]:
    """Search target sequences on the ColabFold server. Returns one A3M text per sequence.

    Protocol as in OpenDDE's `msa_service_client.py`: submit a ticket, poll until
    COMPLETE, download a tar.gz, read `uniref.a3m` and the environmental A3M.
    Sequences are sent with the numeric headers 101, 102, ...
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    query = "".join(f">{101 + i}\n{s}\n" for i, s in enumerate(seqs))

    def call(method, url, **kw):
        for attempt in range(1, 6):
            try:
                r = requests.request(
                    method,
                    url,
                    timeout=30,
                    headers={"User-Agent": "esmfold2-abdev/1.0"},
                    **kw,
                )
                r.raise_for_status()
                return r
            except requests.exceptions.RequestException:
                if attempt == 5:
                    raise
                time.sleep(min(30, 2**attempt))

    out = call(
        "POST", f"{host_url}/ticket/msa", data={"q": query, "mode": "env"}
    ).json()
    for _ in range(60):
        if out.get("status") not in ("UNKNOWN", "RATELIMIT"):
            break
        time.sleep(5 + random.randint(0, 5))
        out = call(
            "POST", f"{host_url}/ticket/msa", data={"q": query, "mode": "env"}
        ).json()
    ticket = out.get("id")
    for _ in range(720):
        if out.get("status") not in ("UNKNOWN", "RUNNING", "PENDING"):
            break
        time.sleep(5 + random.randint(0, 5))
        out = call("GET", f"{host_url}/ticket/{ticket}").json()
    if out.get("status") != "COMPLETE":
        raise RuntimeError(
            f"ColabFold MSA search ended with status {out.get('status')}"
        )

    tar_path = work_dir / "out.tar.gz"
    tar_path.write_bytes(call("GET", f"{host_url}/result/download/{ticket}").content)
    return parse_colabfold_tar(tar_path, work_dir, len(seqs))


def parse_colabfold_tar(tar_path: Path, work_dir: Path, n_seqs: int) -> list[str]:
    """Extract a ColabFold result tar and merge its A3M files per query id.

    The server numbers queries 101, 102, ... and may put several records in one
    file, separated by NUL characters. Returns one A3M text per query, in order.
    """
    work_dir = Path(work_dir).resolve()
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():  # refuse paths that leave work_dir
            if work_dir not in (work_dir / m.name).resolve().parents:
                raise RuntimeError(f"Unsafe tar member: {m.name}")
        tar.extractall(work_dir, filter="data")
    collected: dict[int, list[str]] = {}
    for fname in ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m"):
        f = work_dir / fname
        if not f.exists():
            continue
        new_record, current = True, None
        for line in f.read_text().splitlines(keepends=True):
            if "\x00" in line:
                line, new_record = line.replace("\x00", ""), True
            if line.startswith(">") and new_record:
                current, new_record = int(line[1:].strip()), False
                collected.setdefault(current, [])
            if current is not None:
                collected[current].append(line)
    return ["".join(collected.get(101 + i, [])) for i in range(n_seqs)]


def get_target_msas(
    targets: list[str], cache_dir: Path, host_url: str = COLABFOLD_URL
) -> list[Path]:
    """A3M path for each target chain (T0, T1, ...), searched once and cached.

    The cache key is the same MD5 fingerprint as in OpenDDE. A different target
    list invalidates the cache. A failed search raises an error. There is no
    silent fallback to a single-sequence MSA, because that would change the
    results without notice.
    """
    cache_dir = Path(cache_dir)
    fp_file = cache_dir / "fingerprint.txt"
    paths = [cache_dir / str(i) / "non_pairing.a3m" for i in range(len(targets))]
    fp = target_fingerprint(targets)
    if (
        fp_file.exists()
        and fp_file.read_text().strip() == fp
        and all(p.exists() for p in paths)
    ):
        logger.info("Using cached target MSA in %s", cache_dir)
        return paths
    texts = _colabfold_search(targets, cache_dir / "server", host_url)
    for seq, text, path in zip(targets, texts, paths):
        write_query_first_a3m(text, seq, path)
    fp_file.write_text(fp)
    return paths


def target_msas_from_opendde(json_path: Path, targets: list[str]) -> list[Path]:
    """Reuse the target MSAs of an OpenDDE run (`target_msa_cached.json`).

    Reads `sequences[i].proteinChain.unpairedMsaPath` and checks that each stored
    sequence equals the requested target. The A3M files must still exist at
    those paths. Gives identical target MSAs for OpenDDE and ESMFold2.
    """
    chains = [
        c["proteinChain"]
        for c in json.loads(Path(json_path).read_text())[0]["sequences"]
    ]
    if [c["sequence"] for c in chains] != list(targets):
        raise ValueError(f"Targets in {json_path} differ from prepare.target_sequences")
    paths = [Path(c["unpairedMsaPath"]) for c in chains]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"A3M files listed in {json_path} not found: {missing}")
    return paths


def load_msa(path: Path, max_depth: int = 1024) -> MSA:
    """Read an A3M file into an `esm.utils.msa.MSA`, keeping insertions and the first `max_depth` rows."""
    return MSA.from_a3m(path, max_sequences=max_depth)
