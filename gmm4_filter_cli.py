#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


def logit_transform(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.clip(x, eps, 1.0 - eps)
    return np.log(x / (1.0 - x))


def build_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True, type=str)
    parser.add_argument("--score-col", default="confidence", type=str)
    parser.add_argument("--outdir", required=True, type=str)
    parser.add_argument("--eps", default=1e-6, type=float)
    parser.add_argument("--n-init", default=40, type=int)
    parser.add_argument("--random-state", default=1, type=int)
    parser.add_argument("--reg-covar", default=1e-6, type=float)
    parser.add_argument("--covariance-type", default="full", type=str)
    return parser


def main():
    args = build_argparser().parse_args()

    input_csv = Path(args.input_csv)
    outdir = Path(args.outdir)
    score_col = args.score_col

    if not input_csv.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_csv}")

    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    if score_col not in df.columns:
        raise ValueError(f"Missing score column: {score_col}; available columns: {list(df.columns)}")

    df = df[df[score_col].notna()].copy()
    if len(df) == 0:
        raise ValueError("No usable rows remain after removing missing scores.")

    score = df[score_col].astype(float).to_numpy()
    x = logit_transform(score, eps=args.eps)
    X = x.reshape(-1, 1)

    gmm = GaussianMixture(
        n_components=4,
        covariance_type=args.covariance_type,
        n_init=args.n_init,
        random_state=args.random_state,
        reg_covar=args.reg_covar,
    )
    gmm.fit(X)

    bic = gmm.bic(X)
    aic = gmm.aic(X)

    means_logit = gmm.means_.reshape(-1)
    raw_cluster = gmm.predict(X)
    raw_post = gmm.predict_proba(X)

    order_desc = np.argsort(-means_logit)
    old_to_rank = {int(old_c): int(rank + 1) for rank, old_c in enumerate(order_desc)}

    df["gmm4_logit_score"] = x
    df["gmm4_cluster_raw"] = raw_cluster
    df["gmm4_layer_rank"] = [old_to_rank[int(c)] for c in raw_cluster]

    for rank_idx, old_comp in enumerate(order_desc, start=1):
        df[f"gmm4_post_layer{rank_idx}"] = raw_post[:, int(old_comp)]

    post_sorted = raw_post[:, order_desc]
    df["gmm4_best_layer_rank"] = np.argmax(post_sorted, axis=1) + 1

    df_top2 = df[df["gmm4_layer_rank"].isin([1, 2])].copy()
    drop_cols = [
        "scoreraw",
        "mgcl_logit",
        "prior",
        "edgeid",
        "lr_score_input",
        "distweightij",
        "gmm4_logit_score",
        "gmm4_cluster_raw",
        "gmm4_layer_rank",
        "gmm4_post_layer1",
        "gmm4_post_layer2",
        "gmm4_post_layer3",
        "gmm4_post_layer4",
        "gmm4_best_layer_rank",
    ]
    df_top2 = df_top2.drop(columns=[c for c in drop_cols if c in df_top2.columns])
    out_top2 = outdir / "high_confidence_CEs.csv"
    df_top2.to_csv(out_top2, index=False)

    print("=" * 60)
    print(f"[DONE] 4-component GMM top2 saved: {out_top2}")
    print(f"[INFO] BIC = {bic:.6f}, AIC = {aic:.6f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
