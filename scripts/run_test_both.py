from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime
import csv
import os

import numpy as np

from models.cfair import CFair, CFairConfig
from models.V_FRE import LDPVAEConfig, LDPVariationalEncoder
from models.datasets import load_dataset
from models.evaluation import (
    _get_utility_predictions,
    as_flat_dict,
    eval_fairness,
    eval_leakage,
    eval_utility,
    infer_task_from_y,
    make_split,
)
from models.torch_utils import TrainConfig


def _all_finite(a: np.ndarray) -> bool:
    return np.isfinite(a).all()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=str, default="data")
    p.add_argument("--out-dir", type=str, default="results")
    p.add_argument("--models-dir", type=str, default="models")
    p.add_argument(
        "--save-baseline-models",
        action="store_true",
        help="If set, save trained baseline models (LDP-VAE and CFair) to models/.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="If set, overwrite results/metrics.csv instead of appending.",
    )
    p.add_argument(
        "--datasets",
        type=str,
        default="adult,compas,german",
        help="Comma-separated: adult,compas,german,communities",
    )
    p.add_argument(
        "--baselines",
        type=str,
        default="ldp_vae,cfair",
        help="Comma-separated: ldp_vae,cfair",
    )
    p.add_argument("--seeds", type=str,
                   default="0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20")
    p.add_argument(
        "--downstream-models",
        type=str,
        default="mlp,logreg,rf",
        help="Comma-separated: mlp,logreg,rf (and ridge for regression utility)",
    )

    # Baseline A (V-FRE)
    p.add_argument("--epsilons", type=str,
                   default="0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 100.0")
    p.add_argument("--betas", type=str, default="0.001,0.01,0.1,1,10,100")
    p.add_argument("--noises", type=str,
                   default="laplace,gaussian,rr_exponential")
    p.add_argument("--ldp-epochs-adult", type=int, default=150)
    p.add_argument("--ldp-epochs-compas", type=int, default=100)
    p.add_argument("--ldp-epochs-german", type=int, default=120)
    p.add_argument("--ldp-epochs-communities", type=int, default=120)

    # Baseline B (CFair)
    p.add_argument("--lambdas", type=str,
                   default="0.1,1,10,100, 1000")
    p.add_argument("--cfair-epochs", type=int, default=100)

    return p.parse_args()


def _parse_floats(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


_COLUMNS = [
    "dataset",
    "baseline",
    "seed",
    # baseline A params
    "noise",
    "epsilon",
    "beta",
    # baseline B params
    "lambda",
    # utility
    "utility_task",
    "utility_model",
    "utility_accuracy",
    "utility_auc",
    "utility_mse",
    "utility_r2",
    # leakage
    "leakage_model",
    "leakage_accuracy",
    "leakage_balanced_accuracy",
    "leakage_auc",
    # fairness (only for binary classification tasks)
    "fairness_dp_gap",
    "fairness_eo_gap",
    "fairness_acc_parity_gap",
]


def _write_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    # Ensure fixed columns in output
    fixed = {c: row.get(c, None) for c in _COLUMNS}
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_COLUMNS)
        if not exists:
            w.writeheader()
        w.writerow(fixed)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    betas = _parse_floats(args.betas)
    noises = [x.strip() for x in args.noises.split(",") if x.strip()]
    epsilons = _parse_floats(args.epsilons)
    lambdas = _parse_floats(args.lambdas)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    downstream = [x.strip()
                  for x in args.downstream_models.split(",") if x.strip()]
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    baselines = {x.strip() for x in args.baselines.split(",") if x.strip()}

    out_path = out_dir / "metrics.csv"
    if args.overwrite and out_path.exists():
        out_path.unlink()

    for ds_name in datasets:
        ds = load_dataset(ds_name, args.data_root)
        task = infer_task_from_y(ds.y)
        downstream_binary = [
            m for m in downstream if m in ("mlp", "logreg", "rf")]
        downstream_regression = [
            m for m in downstream if m in ("mlp", "rf", "ridge")]

        # CFair only supports binary y; for communities (regression) we binarize by median as spec'd.
        if ds_name == "communities":
            y_for_cfair = (ds.y >= np.median(ds.y)).astype(np.int64)
        else:
            y_for_cfair = ds.y.astype(np.int64)

        # Per-dataset epochs for Baseline A (paper-aligned for Adult/COMPAS; fixed defaults for others)
        ldp_epochs = {
            "adult": int(args.ldp_epochs_adult),
            "compas": int(args.ldp_epochs_compas),
            "german": int(args.ldp_epochs_german),
            "communities": int(args.ldp_epochs_communities),
        }[ds_name]

        for seed in seeds:
            split = make_split(ds.X, ds.S, ds.y, seed=seed, task=task)
            split_cfair = make_split(
                ds.X, ds.S, y_for_cfair, seed=seed, task="binary")

            # =========================
            # Baseline A: LDP variational encoding (3 noise variants)
            # =========================
            if "ldp_vae" in baselines:
                for eps in epsilons:
                    for beta in betas:
                        for noise in noises:
                            print(
                                f"[{ds_name}] seed={seed} baseline=ldp_vae noise={noise} eps={eps} beta={beta}",
                                flush=True,
                            )
                            ldp_cfg = LDPVAEConfig(
                                z_dim=2,
                                truncation_t=0.5,
                                epsilon=float(eps),
                                beta=float(beta),
                                noise=noise,  # type: ignore[arg-type]
                                rr_k=16,
                            )
                            train_cfg = TrainConfig(
                                seed=seed,
                                batch_size=512 if ds_name == "adult" else 128,
                                lr=1e-3,
                                epochs=ldp_epochs,
                            )
                            model = LDPVariationalEncoder(ldp_cfg, train_cfg).fit(
                                split.X_train, split.S_train, split.y_train
                            )
                            if args.save_baseline_models:
                                md = Path(args.models_dir) / \
                                    "ldp_vae" / ds_name
                                md.mkdir(parents=True, exist_ok=True)
                                fname = f"seed={seed}_eps={eps}_beta={beta}_noise={noise}.pt"
                                model.save(str(md / fname))

                            Z_train = model.transform(split.X_train)
                            Z_test = model.transform(split.X_test)

                            if (not _all_finite(Z_train)) or (not _all_finite(Z_test)):
                                print(
                                    "  WARNING: non-finite Z detected (NaN/Inf) -> skipping this run", flush=True)
                                continue

                            ds_models = downstream_regression if task == "regression" else downstream_binary
                            for m in ds_models:
                                util = eval_utility(
                                    # type: ignore[arg-type]
                                    Z_train, split.y_train, Z_test, split.y_test, model=m
                                )
                                # Compute fairness metrics only for binary classification tasks
                                fairness = None
                                if task == "binary":
                                    y_pred = _get_utility_predictions(
                                        # type: ignore[arg-type]
                                        Z_train, split.y_train, Z_test, model=m
                                    )
                                    fairness = eval_fairness(
                                        y_pred, split.y_test, split.S_test)

                                # Leakage is always binary classification => only binary models
                                for lm in downstream_binary:
                                    leak = eval_leakage(
                                        Z_train,
                                        split.S_train,
                                        Z_test,
                                        split.S_test,
                                        model=lm,  # type: ignore[arg-type]
                                    )

                                    row = {
                                        "dataset": ds_name,
                                        "baseline": "ldp_vae",
                                        "seed": seed,
                                        "noise": noise,
                                        "epsilon": float(eps),
                                        "beta": float(beta),
                                    }
                                    row.update(as_flat_dict(util, "utility_"))
                                    row.update(as_flat_dict(leak, "leakage_"))
                                    if fairness is not None:
                                        row.update(as_flat_dict(
                                            fairness, "fairness_"))
                                    _write_row(out_path, row)

            # =========================
            # Baseline B: CFair (adversarial)
            # =========================
            # Paper uses AdaDelta lr=1.0, batch=512.
            rep_dim = 10 if ds_name == "compas" else 60
            adv_hidden = 10 if ds_name == "compas" else 50

            if "cfair" in baselines:
                for lam in lambdas:
                    print(
                        f"[{ds_name}] seed={seed} baseline=cfair lambda={lam}",
                        flush=True,
                    )
                    cf_cfg = CFairConfig(
                        lambda_adv=float(lam), rep_dim=rep_dim, adv_hidden=adv_hidden
                    )
                    cf_train = TrainConfig(
                        seed=seed,
                        batch_size=512,
                        lr=1.0,
                        epochs=int(args.cfair_epochs),
                    )
                    cf = CFair(cf_cfg, cf_train).fit(
                        split_cfair.X_train, split_cfair.S_train, split_cfair.y_train
                    )
                    if args.save_baseline_models:
                        md = Path(args.models_dir) / "cfair" / ds_name
                        md.mkdir(parents=True, exist_ok=True)
                        fname = f"seed={seed}_lambda={lam}.pt"
                        cf.save(str(md / fname))

                    Z_train = cf.transform(split_cfair.X_train)
                    Z_test = cf.transform(split_cfair.X_test)

                    if (not _all_finite(Z_train)) or (not _all_finite(Z_test)):
                        print(
                            "  WARNING: non-finite Z detected (NaN/Inf) -> skipping this run", flush=True)
                        continue

                    for m in downstream_binary:
                        util = eval_utility(
                            Z_train,
                            split_cfair.y_train,
                            Z_test,
                            split_cfair.y_test,
                            model=m,  # type: ignore[arg-type]
                        )
                        # CFair is always binary classification, so compute fairness
                        y_pred = _get_utility_predictions(
                            # type: ignore[arg-type]
                            Z_train, split_cfair.y_train, Z_test, model=m
                        )
                        fairness = eval_fairness(
                            y_pred, split_cfair.y_test, split_cfair.S_test)

                        for lm in downstream_binary:
                            leak = eval_leakage(
                                Z_train,
                                split_cfair.S_train,
                                Z_test,
                                split_cfair.S_test,
                                model=lm,  # type: ignore[arg-type]
                            )

                            row = {
                                "dataset": ds_name,
                                "baseline": "cfair",
                                "seed": seed,
                                "lambda": float(lam),
                            }
                            row.update(as_flat_dict(util, "utility_"))
                            row.update(as_flat_dict(leak, "leakage_"))
                            row.update(as_flat_dict(fairness, "fairness_"))
                            _write_row(out_path, row)

    # Save results
    report_path = out_dir / "report.txt"
    report_path.write_text(
        "\n".join(
            [
                "Run report (auto-generated)",
                f"timestamp: {datetime.utcnow().isoformat()}Z",
                f"datasets: adult, compas, german, communities",
                f"seeds: {seeds}",
                f"downstream_models: {downstream}",
                "",
                "Baseline A: LDP variational encoding",
                f"epsilons: {epsilons}",
                f"betas: {betas}",
                f"noises: {noises}",
                f"epochs_by_dataset: adult={args.ldp_epochs_adult}, compas={args.ldp_epochs_compas}, german={args.ldp_epochs_german}, communities={args.ldp_epochs_communities}",
                "",
                "Baseline B: CFair (arXiv:1910.07162)",
                f"lambdas: {lambdas}",
                f"epochs: {args.cfair_epochs}",
                "",
                f"output: {out_path.name}",
            ]
        )
        + "\n"
    )
    print(f"Wrote: {out_path}", flush=True)
    print(f"Wrote: {report_path}", flush=True)


if __name__ == "__main__":
    main()
