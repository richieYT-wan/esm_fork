"""Full ESMFold2 pipeline from a CSV file and a config. Run it from the repo root.

Same interface as OpenDDE's `scripts/run.py`:

  python scripts/run.py -c run_config.yaml -i input_sequences.csv -o out_dir -r 0 3

Steps (each one is a separate script, so it can also be run alone):
  1. scripts/prepare.py        MSAs and manifest        (--prepare-only stops here)
  2. scripts/predict.py        folding and ipSAE
  3. scripts/parse_outputs.py  CSV tables in <run dir>/aggregates/

Config keys (`run_config.yaml`). Names match OpenDDE where the meaning is the same.
  prepare: target_sequences (str or list), seeds, name, subset
  predict: model, n_cycle, n_step, n_sample, save_atom_confidence, save_embeddings,
           msa_mode (none | target | target_vhh), target_msa_json, msa_max_depth,
           dtype (float32 | bfloat16), esmc_precision, kernel_backend (none | fused | fast)
"""

import logging
import os
import subprocess
import sys
from argparse import ArgumentParser
from datetime import datetime as dt
from hashlib import md5
from pathlib import Path

from yaml import safe_load

logger = logging.getLogger(__name__)


def parse_args():
    """Command line arguments, the same names as in OpenDDE."""
    p = ArgumentParser(description="Full ESMFold2 pipeline wrapper.")
    p.add_argument("-c", "--config_file", type=Path, required=True)
    p.add_argument(
        "-i", "--input_file", type=Path, required=True, help="CSV with a `vh` column."
    )
    p.add_argument("-o", "--output_dir", type=Path, required=True)
    p.add_argument(
        "-r",
        "--rows",
        metavar=("START", "END"),
        type=int,
        default=[None, None],
        nargs=2,
    )
    p.add_argument(
        "--sabdab-db", default="~/search_database/sabdab_nano/sabdab_nano_db"
    )
    p.add_argument("--n_jobs", type=int, default=16)
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build MSAs and the manifest, then stop.",
    )
    p.add_argument(
        "--cuda_devices",
        nargs="+",
        default=[0],
        type=int,
        help="Single GPU id. Default 0.",
    )
    return p.parse_args()


def build_outdir_and_json_stem(args):
    """Timestamped, hashed run folder and manifest stem, in OpenDDE's format."""
    stamp = dt.now().strftime("%y%m%d_%H%M%S[split]%f")
    hashed = md5(stamp.encode()).hexdigest()[:8]
    stamp = stamp.split("[split]")[0]
    stem = args.input_file.stem
    start, end = args.rows
    if start is not None and end is not None:
        return (
            str(
                args.output_dir
                / f"{stamp}_{stem}_rows_{start:04}_{end:04}_outputs_{hashed}"
            ),
            f"{stem}_rows_{start:04}_{end:04}",
        )
    return (
        str(args.output_dir / f"{stamp}_{stem}_rows_full_dataset_outputs_{hashed}"),
        f"{stem}_rows_full_dataset",
    )


def build_prepare_cmd(config, args, script_dir, json_stem):
    """Command for scripts/prepare.py."""
    prep, pred = config["prepare"], config.get("predict", {})
    targets = prep["target_sequences"]
    targets = [targets] if isinstance(targets, str) else list(targets)
    cmd = [sys.executable, str(script_dir / "prepare.py"),
           "-i", str(args.input_file), "-o", str(args.output_dir), "--output_json", json_stem,
           "--n_jobs", str(args.n_jobs), "--sabdab_db", str(args.sabdab_db),
           "--msa_mode", pred.get("msa_mode", "target_vhh"),
           "-t", *targets, "-s", *[str(s) for s in prep.get("seeds", [0])]]  # fmt: skip
    if args.rows[0] is not None and args.rows[1] is not None:
        cmd += ["-r", str(args.rows[0]), str(args.rows[1])]
    subset = prep.get("subset") or [None, None]
    if subset[0] is not None and subset[1] is not None:
        cmd += ["--subset", str(subset[0]), str(subset[1])]
    if prep.get("name"):
        cmd += ["-n", prep["name"]]
    if pred.get("target_msa_json"):
        cmd += ["--target_msa_json", str(pred["target_msa_json"])]
    return cmd


def build_predict_cmd(config, args, script_dir, output_subdir, json_stem):
    """Command and environment for scripts/predict.py."""
    pred = config.get("predict", {})
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_devices[0])
    # Why: without ccd_path, esm downloads ccd.pkl from Hugging Face (a network call on every run).
    # Absolute path, because predict.py may be started from another folder.
    if pred.get("ccd_path"):
        env["ESMCFOLD_CCD_PATH"] = str(Path(pred["ccd_path"]).expanduser().resolve())
    # Why: with offline mode a missing local file fails at once and no request is sent to the HF Hub.
    if pred.get("hf_offline"):
        env["HF_HUB_OFFLINE"] = "1"
    root = os.environ.get("ESM_ROOT_DIR", ".")
    cmd = [sys.executable, str(script_dir / "predict.py"),
           "-i", str(args.output_dir / f"{json_stem}.json"), "-o", output_subdir,
           "--load_checkpoint_path", str(pred.get("model", f"{root}/checkpoint/ESMFold2.1"))]  # fmt: skip
    for key, flag in [("n_cycle", "--num_loops"), ("n_step", "--num_sampling_steps"),
                      ("n_sample", "--sample"), ("msa_max_depth", "--msa_max_depth")]:  # fmt: skip
        if pred.get(key) is not None:
            cmd += [flag, str(int(pred[key]))]
    for key in ("dtype", "esmc_precision", "kernel_backend"):
        if pred.get(key) is not None:
            cmd += [f"--{key}", str(pred[key])]
    for key in ("save_atom_confidence", "save_embeddings"):
        if pred.get(key):
            cmd.append(f"--{key}")
    return cmd, env


def main():
    """Run prepare, predict and parse in order."""
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    config = safe_load(args.config_file.read_text())
    script_dir = Path(__file__).resolve().parent
    output_subdir, json_stem = build_outdir_and_json_stem(args)

    subprocess.run(build_prepare_cmd(config, args, script_dir, json_stem), check=True)
    if args.prepare_only:
        logger.info("--prepare-only set; skipping predict and parse.")
        return
    cmd, env = build_predict_cmd(config, args, script_dir, output_subdir, json_stem)
    subprocess.run(cmd, env=env, check=True)
    subprocess.run(
        [sys.executable, str(script_dir / "parse_outputs.py"), "-i", output_subdir,
         "-m", str(args.output_dir / f"{json_stem}.json")],
        check=True,
    )  # fmt: skip


if __name__ == "__main__":
    main()
