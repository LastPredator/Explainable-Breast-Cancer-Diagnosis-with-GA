"""
train.py
--------
Orchestrates the full experiment pipeline from the base paper:
    1. Load both UCI Wisconsin breast-cancer datasets.
    2. Stratified train/test split + z-score normalisation (fit on train only).
    3. For each of 6 classifiers:
        a. Baseline 5-fold CV accuracy on the full feature set.
        b. GA feature selection (paper params: pop=40, gen=50, cx=0.85, mut=0.05).
        c. 5-fold CV accuracy on the GA-selected subset.
        d. Train final model on full train (selected features), score on test.
        e. LIME fidelity on the test set.
    4. Generate LIME explanations for representative test instances.
    5. Persist trained models (joblib) and a single results.json for the frontend.

Run from the project root:
    python train.py
or
    python train.py --quick    # smaller GA, faster feedback
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

from pipeline import (
    GAConfig, build_models, cv_accuracy, detect_device, evaluate_on_test,
    explain_instance, fidelity_score, load_original, load_wdbc, run_ga,
    standardise, stratified_split,
)

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
EXPLAIN_DIR = RESULTS_DIR / "explanations"

DATASETS = {
    "wdbc": load_wdbc,
    "original": load_original,
}


def run_one_dataset(ds_key: str, ga_cfg: GAConfig, n_explain: int = 4,
                    fidelity_n: int = 40, skip_fidelity: bool = False,
                    skip_explanations: bool = False, device: str = "cpu",
                    xgb_device: str | None = None) -> dict:
    """Train all 6 models with/without GA on one dataset; return a results dict."""
    print(f"\n{'='*68}\n Dataset: {ds_key}\n{'='*68}")
    ds = DATASETS[ds_key](DATA_DIR)
    print(f"  loaded: {ds.name}  n={ds.n_samples}  features={ds.n_features}")
    print(f"  class balance: {ds.class_balance}")

    X_tr_raw, X_te_raw, y_tr, y_te = stratified_split(ds, test_size=0.2, seed=42)
    X_tr, X_te, scaler = standardise(X_tr_raw, X_te_raw)
    feat_names = ds.feature_names

    models = build_models(seed=42, device=device, xgb_device=xgb_device)
    n_models = len(models)
    out: dict = {
        "dataset_name": ds.name,
        "n_samples": ds.n_samples,
        "n_features": ds.n_features,
        "class_balance": ds.class_balance,
        "feature_names": feat_names,
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "feature_ranges": {
            "min": ds.X.min().tolist(),
            "max": ds.X.max().tolist(),
            "median": ds.X.median().tolist(),
        },
        "models": {},
        "feature_frequency": {f: 0 for f in feat_names},
    }

    # Cache GA results so we can reuse the best subset across phases
    for idx, (name, factory) in enumerate(models.items(), 1):
        print(f"\n  [{idx}/{n_models}] {name}")
        t0 = time.time()

        # 1. Baseline (no GA)
        print(f"    -> 5-fold baseline CV...", flush=True)
        baseline_mean, baseline_std = cv_accuracy(factory, X_tr, y_tr, cv_folds=5)
        baseline_model, baseline_test = evaluate_on_test(factory, X_tr, y_tr, X_te, y_te)
        print(f"       no-GA:  CV {baseline_mean:.4f} ± {baseline_std:.4f}  test {baseline_test:.4f}")

        # 2. GA feature selection (this is the slow phase — verbose progress on)
        print(f"    -> GA feature selection (pop={ga_cfg.population_size}, "
              f"gen={ga_cfg.n_generations}, cv={ga_cfg.cv_folds})...", flush=True)
        ga = run_ga(X_tr, y_tr, feat_names, factory, cfg=ga_cfg,
                    verbose=True, label=name)
        mask = ga.best_mask.astype(bool)
        print(f"       GA: selected {mask.sum()}/{len(feat_names)} features in {ga.generations_run} gens")

        for f in ga.selected_features:
            out["feature_frequency"][f] += 1

        # 3. Train + evaluate on selected features
        print(f"    -> retrain on selected subset...", flush=True)
        X_tr_sel = X_tr[:, mask]
        X_te_sel = X_te[:, mask]
        ga_mean, ga_std = cv_accuracy(factory, X_tr_sel, y_tr, cv_folds=5)
        ga_model, ga_test = evaluate_on_test(factory, X_tr_sel, y_tr, X_te_sel, y_te)
        print(f"       +GA:    CV {ga_mean:.4f} ± {ga_std:.4f}  test {ga_test:.4f}")

        # 4. Fidelity (LIME) — slow; skippable via --no-fidelity
        fid_no_ga = None
        fid_ga = None
        sel_names = [f for f, m in zip(feat_names, mask) if m]
        if not skip_fidelity:
            print(f"    -> LIME fidelity (n={fidelity_n})...", flush=True)
            t_fid = time.time()
            try:
                fid_no_ga = fidelity_score(baseline_model, X_tr, X_te, feat_names,
                                           n_samples=fidelity_n)
            except Exception as e:
                print(f"       !! fidelity (no-GA) failed: {e}")
            try:
                fid_ga = fidelity_score(ga_model, X_tr_sel, X_te_sel, sel_names,
                                        n_samples=fidelity_n)
            except Exception as e:
                print(f"       !! fidelity (+GA) failed: {e}")
            if fid_no_ga is not None and fid_ga is not None:
                print(f"       fidelity:  no-GA {fid_no_ga:.3f}  +GA {fid_ga:.3f}  "
                      f"({time.time() - t_fid:.1f}s)")

        # 5. LIME explanations on n_explain test instances (a mix of B/M)
        explanations = []
        if not skip_explanations:
            print(f"    -> LIME explanations (n={n_explain})...", flush=True)
            t_exp = time.time()
            rng = np.random.default_rng(42)
            benign_idx = np.where(y_te == 0)[0]
            malignant_idx = np.where(y_te == 1)[0]
            chosen = np.concatenate([
                rng.choice(benign_idx, size=min(n_explain // 2, len(benign_idx)), replace=False),
                rng.choice(malignant_idx, size=min(n_explain - n_explain // 2, len(malignant_idx)), replace=False),
            ])
            for ti in chosen:
                try:
                    exp = explain_instance(
                        ga_model, X_tr_sel, X_te_sel[ti], sel_names,
                        num_features=min(10, mask.sum()), num_samples=2000,
                    )
                    exp["test_index"] = int(ti)
                    exp["true_label"] = int(y_te[ti])
                    exp["true_class"] = "benign" if y_te[ti] == 0 else "malignant"
                    exp["raw_values"] = {
                        f: float(X_te_raw[ti, i]) for i, f in enumerate(feat_names)
                    }
                    explanations.append(exp)
                except Exception as e:
                    print(f"       !! explanation failed for idx {ti}: {e}")
            print(f"       explained {len(explanations)} instances ({time.time() - t_exp:.1f}s)")

        # 6. Persist the GA-trained model (used by the API for live predictions)
        model_path = MODELS_DIR / f"{ds_key}_{name.replace(' ', '_')}.joblib"
        joblib.dump({
            "model": ga_model,
            "feature_mask": mask.tolist(),
            "selected_features": sel_names,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "training_data_selected": X_tr_sel,  # needed by LIME for live explanations
        }, model_path)

        out["models"][name] = {
            "no_ga": {
                "cv_accuracy_mean": baseline_mean, "cv_accuracy_std": baseline_std,
                "test_accuracy": baseline_test, "fidelity": fid_no_ga,
            },
            "with_ga": {
                "cv_accuracy_mean": ga_mean, "cv_accuracy_std": ga_std,
                "test_accuracy": ga_test, "fidelity": fid_ga,
                "n_features_selected": int(mask.sum()),
                "selected_features": sel_names,
                "ga_history_best": ga.history_best,
                "ga_history_mean": ga.history_mean,
                "ga_generations": ga.generations_run,
            },
            "explanations": explanations,
            "wall_time_sec": round(time.time() - t0, 2),
        }
        print(f"    [done in {out['models'][name]['wall_time_sec']:.1f}s]")

    # Frequency as percentage of models that selected each feature
    out["feature_frequency_pct"] = {
        f: round(100 * c / n_models, 1) for f, c in out["feature_frequency"].items()
    }
    return out


def main():
    parser = argparse.ArgumentParser(description="Train BC-XAI pipeline")
    parser.add_argument("--quick", action="store_true",
                        help="Use a smaller, faster GA configuration for testing")
    parser.add_argument("--datasets", nargs="+", default=["wdbc", "original"],
                        choices=list(DATASETS.keys()))
    parser.add_argument("--fidelity-n", type=int, default=40,
                        help="Number of test samples used to estimate LIME fidelity")
    parser.add_argument("--no-fidelity", action="store_true",
                        help="Skip LIME fidelity computation (much faster)")
    parser.add_argument("--no-explanations", action="store_true",
                        help="Skip generating LIME explanations (fastest)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Compute device (auto-detects CUDA via nvidia-smi)")
    parser.add_argument("--xgb-cpu", action="store_true",
                        help="Force XGBoost to CPU even if --device cuda. Strongly "
                             "recommended for these dataset sizes — the GA's 10,000-fit "
                             "inner loop on small data is usually slower on GPU due to "
                             "per-call CUDA launch overhead.")
    args = parser.parse_args()

    device = detect_device(args.device)
    xgb_device = "cpu" if args.xgb_cpu else device
    if device == "cuda":
        print("[device] CUDA detected — global device = cuda")
        if xgb_device == "cpu":
            print("         XGBoost forced to CPU via --xgb-cpu (recommended at this scale)")
        else:
            print("         XGBoost on GPU. If it appears to hang on the GA loop, kill")
            print("         and re-run with --xgb-cpu.")
        print("         (sklearn classifiers always stay on CPU; see README for cuML)")
    else:
        print("[device] running on CPU")

    if args.quick:
        ga_cfg = GAConfig(population_size=10, n_generations=8, early_stopping_patience=4, cv_folds=3)
        print("[quick mode] GA: pop=10, gen=8, patience=4, cv=3")
    else:
        ga_cfg = GAConfig()  # paper defaults: pop=40, gen=50, patience=10, cv=5

    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    EXPLAIN_DIR.mkdir(exist_ok=True)

    overall = {"datasets": {}, "config": ga_cfg.__dict__,
               "device": device, "xgb_device": xgb_device}
    t_start = time.time()
    for ds_key in args.datasets:
        overall["datasets"][ds_key] = run_one_dataset(
            ds_key, ga_cfg, fidelity_n=args.fidelity_n,
            skip_fidelity=args.no_fidelity, skip_explanations=args.no_explanations,
            device=device, xgb_device=xgb_device,
        )
    overall["wall_time_sec"] = round(time.time() - t_start, 1)

    # Persist a single JSON the frontend reads via /api/results
    results_path = RESULTS_DIR / "results.json"
    with open(results_path, "w") as f:
        # numpy types -> Python types
        json.dump(overall, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating,)) else int(o) if isinstance(o, (np.integer,)) else str(o))

    print(f"\n{'='*68}\n  total wall time: {overall['wall_time_sec']:.1f}s")
    print(f"  results -> {results_path}")
    print(f"  models  -> {MODELS_DIR}/  ({len(list(MODELS_DIR.glob('*.joblib')))} files)")
    print(f"\n  next: python app.py")


if __name__ == "__main__":
    main()
