"""Step 2 of the ESMFold2 pipeline: fold every design in the manifest.

Counterpart of OpenDDE's `runner/batch_inference.py`. Writes, per design and seed:

  <out>/<design>/seed_<S>/predictions/
    <design>_sample_<k>.cif
    <design>_summary_confidence_sample_<k>.json
    <design>_full_data_sample_<k>.json      only with --save_atom_confidence
    <design>_embeddings_seed_<S>.npz        only with --save_embeddings

Samples are sorted by `ranking_score`, so sample_0 is the best one, as in OpenDDE.
`ranking_score` here is 0.8 * ipTM + 0.2 * pTM. OpenDDE's score also has clash and
disorder terms that ESMFold2 does not provide.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esm.models.esmfold2 import EsmFold2Model  # noqa: E402
from esm.models.esmfold2.types import (  # noqa: E402
    ProteinInput,
    StructurePredictionInput,
)
from esmfold2_metrics.capture import CapturingBuilder, ipsae_all_samples  # noqa: E402
from esmfold2_metrics.msa import load_msa  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args():
    """Command line arguments. `scripts/run.py` builds them from `run_config.yaml`."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("-i", "--manifest", type=Path, required=True)
    p.add_argument("-o", "--output_dir", type=Path, required=True)
    p.add_argument(
        "--load_checkpoint_path",
        required=True,
        help="Local model directory or Hugging Face id.",
    )
    p.add_argument("--num_loops", type=int, default=20, help="Recycling loops.")
    p.add_argument(
        "--num_sampling_steps", type=int, default=200, help="Diffusion steps."
    )
    p.add_argument("--sample", type=int, default=5, help="Diffusion samples per seed.")
    p.add_argument("--msa_max_depth", type=int, default=1024)
    p.add_argument(
        "--dtype",
        choices=["float32", "bfloat16"],
        default="float32",
        help="Weight dtype. Keep float32. bfloat16 failed in the first test (dtype mismatch in the distogram head).",
    )
    p.add_argument(
        "--esmc_precision",
        default="fp8",
        help="Precision of the bundled ESMC backbone (fp8, bf16, ...).",
    )
    p.add_argument(
        "--kernel_backend",
        choices=["none", "fused", "fast"],
        default="fused",
        help="none: reference code. fused: Triton kernels, same results. fast: faster, approximate.",
    )
    p.add_argument("--save_atom_confidence", action="store_true")
    p.add_argument("--save_embeddings", action="store_true")
    return p.parse_args()


def make_input(chains: list[dict], msa_max_depth: int) -> StructurePredictionInput:
    """Model input from manifest chains. Chain ids come from the manifest (H, T0, T1, ...)."""
    seqs = []
    for c in chains:
        msa = load_msa(c["msa"], msa_max_depth) if c.get("msa") else None
        seqs.append(ProteinInput(id=c["id"], sequence=c["sequence"], msa=msa))
    return StructurePredictionInput(sequences=seqs)


def ranking_score(result) -> float:
    """0.8 * ipTM + 0.2 * pTM."""
    return 0.8 * float(result.iptm) + 0.2 * float(result.ptm)


def write_sample(
    pred_dir: Path, name: str, k: int, result, ipsae: dict, num_loops: int, raw_k
):
    """Write the CIF and the summary JSON of one sample. `raw_k` is (pae, atom_plddt) or None."""
    summary = {
        "ptm": float(result.ptm),
        "iptm": float(result.iptm),
        "ranking_score": ranking_score(result),
        "plddt": float(result.plddt.mean())
        * 100.0,  # 0-1 in the model, 0-100 as in OpenDDE
        "num_recycles": num_loops,
        **ipsae,
    }
    (pred_dir / f"{name}_sample_{k}.cif").write_text(result.complex.to_mmcif())
    (pred_dir / f"{name}_summary_confidence_sample_{k}.json").write_text(
        json.dumps(summary, indent=2)
    )
    if raw_k is not None:
        pae, atom_plddt = raw_k
        full = {
            "token_pae": np.round(pae.numpy(), 2).tolist(),
            "atom_plddt": np.round(atom_plddt.numpy(), 4).tolist(),
        }
        (pred_dir / f"{name}_full_data_sample_{k}.json").write_text(json.dumps(full))


def main():
    """Fold all manifest entries and seeds with one loaded model."""
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    entries = json.loads(args.manifest.read_text())
    model = EsmFold2Model.from_pretrained(
        args.load_checkpoint_path,
        device="cuda",
        dtype=getattr(torch, args.dtype),
        esmc_precision=args.esmc_precision,
    ).eval()
    model.set_kernel_backend(
        None if args.kernel_backend == "none" else args.kernel_backend
    )
    builder = CapturingBuilder()

    for entry in entries:
        name = entry["name"]
        spi = make_input(entry["chains"], args.msa_max_depth)
        for seed in entry["seeds"]:
            pred_dir = args.output_dir / name / f"seed_{seed}" / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            results = builder.fold(
                model, spi,
                num_loops=args.num_loops,
                num_sampling_steps=args.num_sampling_steps,
                num_diffusion_samples=args.sample,
                seed=seed,
                msa_max_depth=args.msa_max_depth,
                include_embeddings=args.save_embeddings,
            )  # fmt: skip
            results = results if isinstance(results, list) else [results]
            ipsae = ipsae_all_samples(builder.raw)
            logger.info(
                "%s seed %d: peak GPU memory %.1f GB",
                name, seed, torch.cuda.max_memory_allocated() / 1e9,
            )  # fmt: skip

            # Sort so that sample_0 has the highest ranking score.
            order = sorted(
                range(len(results)), key=lambda j: -ranking_score(results[j])
            )
            for k, j in enumerate(order):
                raw_j = None
                if args.save_atom_confidence:
                    raw = builder.raw
                    raw_j = (raw.pae[j], raw.plddt_per_atom[j][raw.atom_mask])
                write_sample(
                    pred_dir, name, k, results[j], ipsae[j], args.num_loops, raw_j
                )
            if args.save_embeddings:
                emb = results[order[0]].output_embedding_pair_pooled
                np.savez_compressed(
                    pred_dir / f"{name}_embeddings_seed_{seed}.npz",
                    pair_pooled=emb.float().cpu().numpy(),
                )


if __name__ == "__main__":
    main()
