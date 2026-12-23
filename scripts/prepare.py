"""Step 1 of the ESMFold2 pipeline: read the CSV, build MSAs, write a manifest.

Counterpart of OpenDDE's `scripts/make_json_from_csv.py`. Output: one JSON file
with one entry per design:

  {"name": ..., "seeds": [...], "vh": ...,
   "chains": [{"id": "H", "sequence": ..., "msa": <a3m path or null>},
              {"id": "T0", ...}, ...]}

Shared files in the output directory (reused between runs):
  target_msa/   target MSAs and the fingerprint of the targets they belong to
  vh_msa/       one folder per design with the VHH MSA
"""

import argparse
import json
import logging
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esmfold2_metrics.msa import (  # noqa: E402
    build_vhh_msa,
    get_target_msas,
    target_msas_from_opendde,
)
from esmfold2_metrics.naming import design_name  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args():
    """Command line arguments. `scripts/run.py` builds them from `run_config.yaml`."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("-i", "--input_file", type=Path, required=True)
    p.add_argument("-o", "--output_dir", type=Path, required=True)
    p.add_argument("--output_json", required=True, help="Stem of the manifest file.")
    p.add_argument("-r", "--rows", nargs=2, type=int, default=[None, None])
    p.add_argument("-t", "--target_sequences", nargs="+", required=True)
    p.add_argument("-n", "--name", default=None, help="Prefix of the design names.")
    p.add_argument("-s", "--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--subset", nargs=2, default=[None, None], metavar=("COL", "VALUE"))
    p.add_argument(
        "--msa_mode",
        choices=["none", "target", "target_vhh"],
        default="target_vhh",
        help="none: single sequence. target: target MSA only. target_vhh: target and VHH MSA.",
    )
    p.add_argument(
        "--sabdab_db", default="./search_database/sabdab_nano/sabdab_nano_db"
    )
    p.add_argument(
        "--target_msa_json",
        default=None,
        help="target_msa_cached.json of an OpenDDE run. Reuses its target MSAs.",
    )
    p.add_argument("--n_jobs", type=int, default=16)
    return p.parse_args()


def select_rows(df: pd.DataFrame, subset, rows) -> pd.DataFrame:
    """Apply the `subset` filter, then the `[start, end)` row slice, as OpenDDE does."""
    if subset[0] not in (None, "None") and subset[1] not in (None, "None"):
        df = df.query(f'{subset[0]}=="{subset[1]}"')
    if rows[0] is not None and rows[1] is not None:
        df = df.iloc[max(rows[0], 0) : min(len(df), rows[1])]
    return df


def vhh_msa_for_row(item, msa_dir: Path, sabdab_db: str, threads: int):
    """Build the VHH MSA of one design. Returns (name, a3m path as str)."""
    name, vh = item
    return name, str(build_vhh_msa(vh, name, msa_dir, sabdab_db, threads=threads))


def main():
    """Build the manifest for the requested rows."""
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df = select_rows(pd.read_csv(args.input_file), args.subset, args.rows)
    prefix = args.name or args.input_file.stem
    # The index restarts at 0 inside every row range, as in OpenDDE.
    names = [design_name(prefix, i, vh) for i, vh in enumerate(df["vh"])]
    targets = list(args.target_sequences)

    # Target MSAs (public ColabFold server, target sequences only) or none.
    target_msas = [None] * len(targets)
    if args.msa_mode in ("target", "target_vhh"):
        if args.target_msa_json:
            target_msas = target_msas_from_opendde(args.target_msa_json, targets)
        else:
            target_msas = get_target_msas(targets, out_dir / "target_msa")

    # VHH MSAs: local MMseqs2 only. Several searches in parallel, a few threads each.
    vhh_msas = {}
    if args.msa_mode == "target_vhh":
        db = str(Path(args.sabdab_db).expanduser().absolute())
        if not Path(db + ".dbtype").exists():
            raise FileNotFoundError(f"SAbDab-nano MMseqs2 database not found: {db}")
        work = partial(
            vhh_msa_for_row, msa_dir=out_dir / "vh_msa", sabdab_db=db, threads=4
        )
        with Pool(max(1, args.n_jobs // 4)) as pool:
            vhh_msas = dict(pool.map(work, zip(names, df["vh"])))

    entries = []
    for name, vh in zip(names, df["vh"]):
        chains = [{"id": "H", "sequence": vh, "msa": vhh_msas.get(name)}]
        for i, (seq, msa) in enumerate(zip(targets, target_msas)):
            chains.append(
                {"id": f"T{i}", "sequence": seq, "msa": str(msa) if msa else None}
            )
        entries.append({"name": name, "seeds": args.seeds, "vh": vh, "chains": chains})

    out_file = out_dir / f"{args.output_json}.json"
    out_file.write_text(json.dumps(entries, indent=2))
    logger.info("Wrote %d entries to %s", len(entries), out_file)


if __name__ == "__main__":
    main()
