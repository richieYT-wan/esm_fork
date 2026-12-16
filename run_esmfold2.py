"""Fold VHH-target pairs with ESMFold2 and write ipSAE metrics.

Untested draft. It reads the same two files as OpenDDE:
  input_sequences.csv  needs a `vh` column
  run_config.yaml      keys used: prepare.target_sequences, prepare.seeds,
                       prepare.name, predict.model, predict.n_sample,
                       predict.num_loops, predict.num_sampling_steps

No MSA is used yet (single-sequence mode). Chains are named H, T0, T1, ...

Usage (from the repo root):
  python run_esmfold2.py -c run_config.yaml -i input_sequences.csv \
      -o out_dir -r 0 3
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

from esm.models.esmfold2 import EsmFold2Model
from esm.models.esmfold2.types import ProteinInput, StructurePredictionInput
from esmfold2_metrics.capture import CapturingBuilder, ipsae_all_samples


def make_input(vh: str, targets: list[str]) -> StructurePredictionInput:
    """Build the model input: chain H is the VHH, T0..Tn are the target chains."""
    chains = [ProteinInput(id="H", sequence=vh)]
    for i, seq in enumerate(targets):
        chains.append(ProteinInput(id=f"T{i}", sequence=seq))
    return StructurePredictionInput(sequences=chains)


def design_name(prefix: str, row: int, vh: str, targets: list[str]) -> str:
    """Folder name `<prefix>_id_<row, 6 digits>_<12-character hash>`.

    The hash recipe is a placeholder. Match it to OpenDDE before comparing runs.
    """
    digest = hashlib.sha1((vh + "|" + "|".join(targets)).encode()).hexdigest()[:12]
    return f"{prefix}_id_{row:06d}_{digest}"


def main():
    """Run all rows in the requested range and write CIFs, JSONs and one CSV."""
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", required=True)
    p.add_argument("-i", "--input_csv", required=True)
    p.add_argument("-o", "--output_dir", required=True)
    p.add_argument(
        "-r", "--rows", nargs=2, type=int, required=True, metavar=("START", "END")
    )
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    prep, pred = cfg["prepare"], cfg.get("predict", {})
    targets = prep["target_sequences"]
    targets = [targets] if isinstance(targets, str) else list(targets)
    seeds = prep.get("seeds", [0])

    df = pd.read_csv(args.input_csv)
    out_dir = Path(args.output_dir)

    model = EsmFold2Model.from_pretrained(
        pred.get("model", "biohub/ESMFold2.1"), device="cuda"
    ).eval()
    builder = CapturingBuilder()

    rows = []
    for row in range(args.rows[0], min(args.rows[1], len(df))):
        vh = df.loc[row, "vh"]
        name = design_name(prep.get("name", "design"), row, vh, targets)
        spi = make_input(vh, targets)
        for seed in seeds:
            results = builder.fold(
                model,
                spi,
                num_loops=pred.get("num_loops", 20),
                num_sampling_steps=pred.get("num_sampling_steps", 200),
                num_diffusion_samples=pred.get("n_sample", 5),
                seed=seed,
            )
            if not isinstance(results, list):
                results = [results]
            metrics = ipsae_all_samples(builder.raw)
            pred_dir = out_dir / name / f"seed_{seed}" / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            for k, (res, ipsae) in enumerate(zip(results, metrics)):
                summary = {
                    "ptm": res.ptm,
                    "iptm": res.iptm,
                    "plddt_mean": float(res.plddt.mean()),
                    **ipsae,
                }
                (pred_dir / f"{name}_sample_{k}.cif").write_text(res.complex.to_mmcif())
                (pred_dir / f"{name}_summary_confidence_sample_{k}.json").write_text(
                    json.dumps(summary, indent=2)
                )
                rows.append(
                    {"design": name, "row": row, "seed": seed, "sample": k, **summary}
                )

    agg = out_dir / "consolidated_aggregates"
    agg.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(agg / "confidence_merged.csv", index=False)


if __name__ == "__main__":
    main()
