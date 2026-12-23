"""Step 3 of the ESMFold2 pipeline: collect confidence JSONs into CSV tables.

Adapted from OpenDDE's `scripts/parse_outputs.py`. The aggregation code is the
same, so the tables have the same layout and `confidence_merged.csv` can be
joined with OpenDDE results. Differences: the VHH sequence is read from the
manifest (not from the CIF files), and there is no joblib dependency.

Directory layout expected:
  <indir>/<design>/seed_<S>/predictions/<design>_summary_confidence_sample_<K>.json
Output (default `<indir>/aggregates/`): confidence_long.csv, confidence_agg_*.csv,
confidence_merged.csv.
"""

import json
import re
import sys
from argparse import ArgumentParser
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esmfold2_metrics.naming import (  # noqa: E402
    generate_evalengine_hash,
    generate_fablab_hash,
)

ID_COLS = ["seq_id", "mab_id", "vh", "eval_hash", "fablab_hash"]


def parse_args():
    """Command line arguments."""
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("-i", "--input_dir", type=Path, required=True)
    p.add_argument(
        "-m",
        "--manifest",
        type=Path,
        required=True,
        help="Manifest written by prepare.py.",
    )
    p.add_argument("-o", "--output_dir", type=Path, default=None)
    p.add_argument(
        "--rank_by",
        default="ranking_score",
        help='Score used to pick the "best" (seed, sample).',
    )
    p.add_argument("--best_sample_idx", type=int, default=0)
    p.add_argument("--top_n", type=int, default=3)
    return p.parse_args()


def build_seq_df(manifest: Path, seq_ids: list[str]) -> pd.DataFrame:
    """One row per design with the VHH sequence and its hashes."""
    vh_of = {e["name"]: e["vh"] for e in json.loads(manifest.read_text())}
    df = pd.DataFrame({"seq_id": seq_ids, "vh": [vh_of[s] for s in seq_ids]})
    df["eval_hash"] = df["vh"].apply(generate_evalengine_hash)
    df["fablab_hash"] = df["vh"].apply(generate_fablab_hash)
    df["mab_id"] = df["eval_hash"] + "_" + df["fablab_hash"]
    return df[ID_COLS]


def load_confidence(path: Path) -> dict:
    """Numeric fields of one summary JSON. Lists are reduced to mean, min and max."""
    flat = {}
    for k, v in json.loads(path.read_text()).items():
        if isinstance(v, (int, float)):
            flat[k] = v
        elif isinstance(v, list) and v and isinstance(v[0], (int, float)):
            arr = np.asarray(v, dtype=float)
            flat.update(
                {
                    f"{k}_mean": float(arr.mean()),
                    f"{k}_min": float(arr.min()),
                    f"{k}_max": float(arr.max()),
                }
            )
    return flat


def build_long_df(indir: Path) -> pd.DataFrame:
    """One row per (design, seed, sample)."""
    rows = []
    for jf in sorted(
        glob(f"{indir}/**/*summary_confidence_sample_*.json", recursive=True)
    ):
        jf = Path(jf)
        rows.append(
            {
                "seq_id": jf.parents[2].name,  # <design>/seed_<S>/predictions/file.json
                "seed": int(re.search(r"seed_(\d+)", str(jf.parents[1].name)).group(1)),
                "sample_idx": int(re.search(r"sample_(\d+)", jf.name).group(1)),
                **load_confidence(jf),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["seq_id", "seed", "sample_idx"])
        .reset_index(drop=True)
    )


def agg_mean_std(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Mean, std and count of every numeric column per group (columns `<x>_mean`, ...)."""
    metrics = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in ("seed", "sample_idx")
    ]
    out = df.groupby(group_cols, as_index=False)[metrics].agg(["mean", "std", "count"])
    out.columns = [
        c[0] if c[1] == "" else f"{c[0]}_{c[1]}" for c in out.columns.to_flat_index()
    ]
    return out


def clean_df_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Drop `_count` columns and move the id columns first."""
    df = df.drop(columns=[c for c in df.columns if "_count" in c])
    return df[
        [c for c in ID_COLS if c in df.columns]
        + [c for c in df.columns if c not in ID_COLS]
    ]


def aggregate(long_df, rank_by="ranking_score", best_sample_idx=0, top_n=3) -> dict:
    """The aggregate tables of OpenDDE: all, per_sample, best_sample, best_overall, top<N>."""
    aggs = {"all": agg_mean_std(long_df, ["seq_id"])}
    aggs["per_sample"] = agg_mean_std(long_df, ["seq_id", "sample_idx"])
    aggs["best_sample"] = agg_mean_std(
        long_df[long_df["sample_idx"] == best_sample_idx], ["seq_id"]
    )
    if rank_by not in long_df.columns:
        rank_by = next(
            c for c in ("iptm", "ptm", "ipsae_local_min") if c in long_df.columns
        )
        print(f"[warn] rank_by not found, using {rank_by!r}", file=sys.stderr)
    aggs["best_overall"] = long_df.loc[
        long_df.groupby("seq_id")[rank_by].idxmax()
    ].reset_index(drop=True)
    s0 = long_df.query("sample_idx==0").sort_values(
        ["seq_id", rank_by], ascending=False
    )
    # One row per seed here, so head(top_n) is the top-N seeds (or all seeds, if fewer).
    topn = s0.groupby("seq_id").head(top_n)
    topn_agg = agg_mean_std(topn, ["seq_id"]).set_index("seq_id")
    topn_agg["top_seeds"] = topn.groupby("seq_id")["seed"].apply(
        lambda x: ",".join(str(z) for z in x.values)
    )
    aggs[f"top{top_n}"] = topn_agg.reset_index()
    return aggs


def main():
    """Write the CSV tables."""
    args = parse_args()
    out_dir = args.output_dir or (args.input_dir / "aggregates")
    out_dir.mkdir(parents=True, exist_ok=True)

    long_df = build_long_df(args.input_dir)
    seq_df = build_seq_df(args.manifest, sorted(long_df["seq_id"].unique()))
    long_df = long_df.merge(seq_df, on="seq_id", how="left")
    aggs = aggregate(long_df, args.rank_by, args.best_sample_idx, args.top_n)

    long_df.to_csv(out_dir / "confidence_long.csv", index=False)
    for name, df in aggs.items():
        if name != "best_overall":
            df = df.merge(seq_df, on="seq_id", how="left")
        aggs[name] = clean_df_cols(df)
        aggs[name].to_csv(out_dir / f"confidence_agg_{name}.csv", index=False)

    # Merged table: best (seed, sample) as `_best`, mean over seeds of sample_0, top-N seeds as `_top<N>_mean`.
    best = aggs["best_overall"].rename(
        columns={
            c: f"{c}_best" for c in aggs["best_overall"].columns if c not in ID_COLS
        }
    )
    topn = aggs[f"top{args.top_n}"]
    topn = topn.rename(
        columns={
            c: c.replace("_mean", f"_top{args.top_n}_mean").replace(
                "_std", f"_top{args.top_n}_std"
            )
            for c in topn.columns
            if c.endswith("_mean") or c.endswith("_std")
        }
    )
    merged = best.merge(aggs["best_sample"], on=ID_COLS).merge(topn, on=ID_COLS)
    merged.to_csv(out_dir / "confidence_merged.csv", index=False)
    print(f"[info] Wrote {len(merged)} designs to {out_dir / 'confidence_merged.csv'}")


if __name__ == "__main__":
    main()
