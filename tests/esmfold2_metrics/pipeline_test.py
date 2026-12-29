"""Offline tests for naming, MSA helpers and row selection. No GPU, no network."""

import ast
import io
import json
import os
import re
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from esmfold2_metrics.msa import (
    load_msa,
    parse_colabfold_tar,
    target_msas_from_opendde,
    write_query_first_a3m,
)
from esmfold2_metrics.naming import (
    design_name,
    generate_fablab_hash,
    target_fingerprint,
)
from scripts.prepare import select_rows

OPENDDE = Path(
    os.environ.get("OPENDDE_ROOT", "~/ab-develop/projects/uc_bind_pred/OpenDDE")
).expanduser()
VH = "QVQLVESGGGLVQAGGSLRLSCAASGITFDIYHMRWYRQAPGKQRETVATILSSGRTTYADSVKGRFTISRDNAANMMYLQMNSLKPEDTAVYYCNTLSPGSWGQGTQVTVSS"


def test_fablab_hash_matches_opendde():
    """Our copy gives the same hash as the OpenDDE function (read from its source file)."""
    src = OPENDDE / "scripts" / "make_json_from_csv.py"
    if not src.exists():
        pytest.skip("OpenDDE not found")
    node = next(
        n
        for n in ast.parse(src.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "generate_fablab_hash"
    )
    ns = {}
    exec("import hashlib\n" + ast.unparse(node), ns)
    for seq in [VH, "EVQL", "A"]:
        assert generate_fablab_hash(seq) == ns["generate_fablab_hash"](seq)


def test_design_name_format():
    """Name is `<prefix>_id_<6 digits>_<12 base-36 characters>`."""
    assert re.fullmatch(r"pre_id_000003_[0-9A-Z]{12}", design_name("pre", 3, VH))


def test_target_fingerprint_joins_with_pipe():
    """A list and the same sequences joined with `|` give the same key."""
    assert target_fingerprint(["AA", "CC"]) == target_fingerprint("AA|CC")


def test_select_rows_restarts_index_after_slice():
    """Row slice is applied after the subset filter, as in OpenDDE."""
    df = pd.DataFrame({"vh": list("abcdef"), "t": ["x", "y"] * 3})
    out = select_rows(df, ["t", "x"], [1, 3])
    assert list(out["vh"]) == ["c", "e"]


def test_query_first_a3m_removes_nul_and_adds_missing_query(tmp_path):
    """Result starts with the query. NUL bytes from mmseqs are removed."""
    p = tmp_path / "a.a3m"
    write_query_first_a3m(">hit1\nEVQLaa\n>hit2\nEV-L\n\x00", "AAAA", p)
    lines = p.read_text().splitlines()
    assert lines[:2] == [">query", "AAAA"]
    assert "\x00" not in p.read_text()
    assert len(lines) == 6


def test_query_first_a3m_renames_header_when_query_present(tmp_path):
    """If row 0 is the query (insertions ignored), only its header changes."""
    p = tmp_path / "a.a3m"
    write_query_first_a3m(">101\nEVQL\n>x\nEVQLa\n", "EVQL", p)
    assert p.read_text().splitlines()[:2] == [">query", "EVQL"]
    assert len(p.read_text().splitlines()) == 4


def test_load_msa_keeps_query_as_row_zero_and_depth_limit(tmp_path):
    """`load_msa` reads A3M with the query first and respects max_depth."""
    p = tmp_path / "a.a3m"
    write_query_first_a3m(">h\nEVQL\n>h2\nEVQM\n>h3\nEVQN\n", "EVQL", p)
    assert load_msa(p).sequences[0] == "EVQL"
    assert load_msa(p, max_depth=2).depth == 2


def test_parse_colabfold_tar_splits_records_by_query_id(tmp_path):
    """Two queries in one file (NUL separated) come back in query order."""
    text = ">101\nAAAA\n>hitA\nAAAC\n\x00>102\nCCCC\n>hitB\nCCCD\n\x00"
    tar_path = tmp_path / "out.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        data = text.encode()
        info = tarfile.TarInfo("uniref.a3m")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    texts = parse_colabfold_tar(tar_path, tmp_path / "x", 2)
    assert (
        texts[0].startswith(">101\nAAAA")
        and "hitA" in texts[0]
        and "hitB" not in texts[0]
    )
    assert texts[1].startswith(">102\nCCCC") and "hitB" in texts[1]


def test_target_msas_from_opendde_checks_sequence_and_files(tmp_path):
    """Paths are read from the OpenDDE JSON. A different target sequence is rejected."""
    a3m = tmp_path / "non_pairing.a3m"
    a3m.write_text(">q\nAAAA\n")
    js = tmp_path / "target_msa_cached.json"
    js.write_text(
        json.dumps(
            [
                {
                    "sequences": [
                        {
                            "proteinChain": {
                                "sequence": "AAAA",
                                "unpairedMsaPath": str(a3m),
                            }
                        }
                    ]
                }
            ]
        )
    )
    assert target_msas_from_opendde(js, ["AAAA"]) == [a3m]
    with pytest.raises(ValueError):
        target_msas_from_opendde(js, ["CCCC"])


def test_predict_env_sets_ccd_path_and_offline_only_when_configured():
    """run.py passes ccd_path and hf_offline to predict.py through environment variables, and only when set."""
    from types import SimpleNamespace

    from scripts.run import build_predict_cmd

    args = SimpleNamespace(output_dir=Path("out"), cuda_devices=[0])
    cfg = {"predict": {"ccd_path": "x/ccd.pkl", "hf_offline": True}}
    _, env = build_predict_cmd(cfg, args, Path("scripts"), "out/x", "stem")
    assert env["ESMCFOLD_CCD_PATH"] == str(Path("x/ccd.pkl").resolve())
    assert env["HF_HUB_OFFLINE"] == "1"
    _, env_default = build_predict_cmd(
        {"predict": {}}, args, Path("scripts"), "out/x", "stem"
    )
    assert env_default.get("ESMCFOLD_CCD_PATH") == os.environ.get("ESMCFOLD_CCD_PATH")
    assert env_default.get("HF_HUB_OFFLINE") == os.environ.get("HF_HUB_OFFLINE")
