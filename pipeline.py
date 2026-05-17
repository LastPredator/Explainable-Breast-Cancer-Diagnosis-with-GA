"""
pipeline.py
Provides:
    - Dataset loaders for WDBC (569 samples, 30 features) and
      Wisconsin Original (699 samples, 9 features).
    - Preprocessing: median imputation, z-score normalisation, stratified split.
    - Genetic Algorithm feature selector (paper Section 3.4 + Eq. 1-2).
    - Six classifiers with paper hyper-parameters (Table 6).
    - LIME-based local explanations + fidelity scoring (Eq. 17).

This module is import-only. Use train.py to orchestrate a full run.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# ============================================================================
# Device detection
# ============================================================================

def detect_device(prefer: str = "auto") -> str:
    """
    Resolve which device to train on. Returns 'cuda' or 'cpu'.

    prefer:
        'auto' -> use CUDA if nvidia-smi is reachable, else CPU.
        'cpu'  -> force CPU.
        'cuda' -> force CUDA (will surface XGBoost errors if no GPU).
    """
    if prefer == "cpu":
        return "cpu"
    if prefer == "cuda":
        return "cuda"
    # auto
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, timeout=2)
        if r.returncode == 0:
            return "cuda"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return "cpu"


# ============================================================================
# Dataset loading
# ============================================================================

WDBC_FEATURE_NAMES = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se",
    "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave_points_worst", "symmetry_worst", "fractal_dimension_worst",
]

ORIGINAL_FEATURE_NAMES = [
    "clump_thickness", "uniformity_cell_size", "uniformity_cell_shape",
    "marginal_adhesion", "single_epithelial_cell_size", "bare_nuclei",
    "bland_chromatin", "normal_nucleoli", "mitoses",
]


@dataclass
class Dataset:
    """A loaded, named breast-cancer dataset."""
    name: str
    X: pd.DataFrame
    y: np.ndarray  # 0 = benign, 1 = malignant
    feature_names: list[str]

    @property
    def n_samples(self) -> int:
        return len(self.y)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def class_balance(self) -> dict[str, int]:
        return {
            "benign": int((self.y == 0).sum()),
            "malignant": int((self.y == 1).sum()),
        }


def load_wdbc(data_dir: Path | str) -> Dataset:
    """Load WDBC (Diagnostic) — 569 samples, 30 features.

    Prefers data.csv (CSV with headers) when present. Falls back to wdbc.data
    (raw UCI format, no headers). Normalises 'concave points_*' (space, as in
    the Kaggle CSV) to 'concave_points_*' (underscore) so feature names match
    what the rest of the pipeline expects.
    """
    data_dir = Path(data_dir)
    csv_path = data_dir / "data.csv"
    raw_path = data_dir / "wdbc.data"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        # The Kaggle CSV has a trailing comma in the header which produces an
        # 'Unnamed: 32' column on load — drop it.
        df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
        # 'concave points_*' (space) -> 'concave_points_*' (underscore)
        df.columns = [c.replace("concave points", "concave_points") for c in df.columns]
        y = (df["diagnosis"] == "M").astype(int).to_numpy()
        X = df[WDBC_FEATURE_NAMES].copy()
    elif raw_path.exists():
        cols = ["id", "diagnosis"] + WDBC_FEATURE_NAMES
        df = pd.read_csv(raw_path, header=None, names=cols)
        y = (df["diagnosis"] == "M").astype(int).to_numpy()
        X = df[WDBC_FEATURE_NAMES].copy()
    else:
        raise FileNotFoundError(
            f"Neither data.csv nor wdbc.data found in {data_dir}. "
            f"Expected one of:\n  {csv_path}\n  {raw_path}"
        )

    return Dataset("WDBC", X, y, WDBC_FEATURE_NAMES)


def load_original(data_dir: Path | str) -> Dataset:
    """Load Wisconsin Original — 699 samples, 9 features (some '?' missing)."""
    path = Path(data_dir) / "breast-cancer-wisconsin.data"
    cols = ["id"] + ORIGINAL_FEATURE_NAMES + ["class"]
    df = pd.read_csv(path, header=None, names=cols, na_values="?")
    # Median imputation on bare_nuclei (the only column with '?' in this dataset)
    df = df.fillna(df.median(numeric_only=True))
    # class is 2 (benign) or 4 (malignant) -> remap to 0/1
    y = (df["class"] == 4).astype(int).to_numpy()
    X = df[ORIGINAL_FEATURE_NAMES].copy()
    return Dataset("Wisconsin-Original", X, y, ORIGINAL_FEATURE_NAMES)


# ============================================================================
# Preprocessing
# ============================================================================

def standardise(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Z-score normalisation, fit on train only to avoid leakage."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, scaler


def stratified_split(ds: Dataset, test_size: float = 0.2, seed: int = 42):
    """Stratified train/test split. Validation is handled by k-fold inside GA."""
    X_train, X_test, y_train, y_test = train_test_split(
        ds.X.to_numpy(), ds.y,
        test_size=test_size, stratify=ds.y, random_state=seed,
    )
    return X_train, X_test, y_train, y_test


# ============================================================================
# Classifiers (paper Table 6 hyper-parameters)
# ============================================================================

def build_models(seed: int = 42, device: str = "cpu",
                 xgb_device: str | None = None) -> dict[str, Callable]:
    """
    Return a dict {name: factory()} of fresh classifier instances.

    XGBoost is GPU-accelerated when its device is 'cuda'. The other classifiers
    come from scikit-learn which has no first-class GPU support; at the dataset
    sizes involved (~600 samples) GPU offload offers no speedup anyway because
    of launch overhead. See README for cuML notes if you really want all-GPU.

    `xgb_device` overrides XGBoost's device specifically — useful because the
    GA's 10,000-fit inner loop on a 455-sample fold is often *slower* on GPU
    than on CPU due to per-call CUDA launch overhead. Pass 'cpu' here to keep
    XGBoost on CPU even when the global device is 'cuda'.
    """
    xgb_dev = xgb_device if xgb_device is not None else device

    xgb_kwargs = dict(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        eval_metric="logloss", random_state=seed, verbosity=0,
    )
    if xgb_dev == "cuda":
        # XGBoost 2.x API — uses 'hist' tree method on the GPU
        xgb_kwargs["device"] = "cuda"
        xgb_kwargs["tree_method"] = "hist"
    else:
        xgb_kwargs["n_jobs"] = -1

    return {
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=100, max_depth=10, criterion="gini", random_state=seed, n_jobs=-1,
        ),
        "XGBoost": lambda: XGBClassifier(**xgb_kwargs),
        "Decision Tree": lambda: DecisionTreeClassifier(
            criterion="entropy", max_depth=8, random_state=seed,
        ),
        "SVM": lambda: SVC(
            kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=seed,
        ),
        "KNN": lambda: KNeighborsClassifier(
            n_neighbors=5, metric="minkowski", p=2, n_jobs=-1,
        ),
        "Naive Bayes": lambda: GaussianNB(var_smoothing=1e-9),
    }


# ============================================================================
# Genetic Algorithm for feature selection (paper Section 3.4)
# ============================================================================

@dataclass
class GAConfig:
    population_size: int = 40
    n_generations: int = 50
    crossover_prob: float = 0.85
    mutation_prob: float = 0.05
    early_stopping_patience: int = 10
    cv_folds: int = 5
    seed: int = 42


@dataclass
class GAResult:
    best_mask: np.ndarray
    best_fitness: float
    history_best: list[float] = field(default_factory=list)
    history_mean: list[float] = field(default_factory=list)
    selected_features: list[str] = field(default_factory=list)
    generations_run: int = 0


def _fitness(mask: np.ndarray, X: np.ndarray, y: np.ndarray,
             model_factory: Callable, cv_folds: int, seed: int) -> float:
    """Mean CV accuracy on the selected feature subset (paper Eq. 1)."""
    if mask.sum() == 0:
        return 0.0
    Xs = X[:, mask.astype(bool)]
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scores = []
    for tr, va in skf.split(Xs, y):
        m = model_factory()
        m.fit(Xs[tr], y[tr])
        scores.append(m.score(Xs[va], y[va]))
    return float(np.mean(scores))


def _tournament(pop: list[np.ndarray], fits: list[float], k: int = 3, rng: random.Random | None = None) -> np.ndarray:
    """Tournament selection — picks the best of k random individuals."""
    rng = rng or random
    contenders = rng.sample(range(len(pop)), k)
    winner = max(contenders, key=lambda i: fits[i])
    return pop[winner].copy()


def _crossover(p1: np.ndarray, p2: np.ndarray, prob: float, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Single-point crossover."""
    if rng.random() > prob or len(p1) < 2:
        return p1.copy(), p2.copy()
    point = rng.randint(1, len(p1) - 1)
    c1 = np.concatenate([p1[:point], p2[point:]])
    c2 = np.concatenate([p2[:point], p1[point:]])
    return c1, c2


def _mutate(ind: np.ndarray, prob: float, rng: random.Random) -> np.ndarray:
    """Bit-flip mutation per locus (paper Eq. 2 — XOR with a mutation mask)."""
    mask = np.array([rng.random() < prob for _ in range(len(ind))], dtype=int)
    return np.bitwise_xor(ind.astype(int), mask)


def run_ga(X: np.ndarray, y: np.ndarray, feature_names: list[str],
           model_factory: Callable, cfg: GAConfig | None = None,
           verbose: bool = True, label: str = "GA") -> GAResult:
    """Run the GA feature selector for a given classifier.

    With verbose=True (default), prints one line per generation showing the
    elapsed time, best/mean fitness, and stagnation counter — useful so a
    long-running GA doesn't appear frozen.
    """
    cfg = cfg or GAConfig()
    rng = random.Random(cfg.seed)
    np.random.seed(cfg.seed)

    n_features = X.shape[1]
    # Initial population: random binary masks, biased to ~half the features on
    population = [
        np.random.binomial(1, 0.5, size=n_features) for _ in range(cfg.population_size)
    ]
    # Guard against any all-zero individual
    for i, ind in enumerate(population):
        if ind.sum() == 0:
            ind[rng.randint(0, n_features - 1)] = 1
            population[i] = ind

    t_init = time.time()
    fitnesses = [_fitness(ind, X, y, model_factory, cfg.cv_folds, cfg.seed) for ind in population]

    best_idx = int(np.argmax(fitnesses))
    best_mask = population[best_idx].copy()
    best_fit = fitnesses[best_idx]

    history_best, history_mean = [best_fit], [float(np.mean(fitnesses))]
    stagnation = 0
    gens_run = 0

    if verbose:
        print(f"      [{label}] init pop={cfg.population_size}  "
              f"best={best_fit:.4f}  ({time.time() - t_init:.1f}s)", flush=True)

    for gen in range(cfg.n_generations):
        t_gen = time.time()
        gens_run = gen + 1
        # Build next generation via tournament + crossover + mutation
        new_pop = [best_mask.copy()]  # elitism: always keep the best
        while len(new_pop) < cfg.population_size:
            p1 = _tournament(population, fitnesses, rng=rng)
            p2 = _tournament(population, fitnesses, rng=rng)
            c1, c2 = _crossover(p1, p2, cfg.crossover_prob, rng)
            c1 = _mutate(c1, cfg.mutation_prob, rng)
            c2 = _mutate(c2, cfg.mutation_prob, rng)
            if c1.sum() == 0:
                c1[rng.randint(0, n_features - 1)] = 1
            if c2.sum() == 0:
                c2[rng.randint(0, n_features - 1)] = 1
            new_pop.append(c1)
            if len(new_pop) < cfg.population_size:
                new_pop.append(c2)

        population = new_pop
        fitnesses = [_fitness(ind, X, y, model_factory, cfg.cv_folds, cfg.seed) for ind in population]

        gen_best_idx = int(np.argmax(fitnesses))
        gen_best_fit = fitnesses[gen_best_idx]

        if gen_best_fit > best_fit + 1e-9:
            best_fit = gen_best_fit
            best_mask = population[gen_best_idx].copy()
            stagnation = 0
        else:
            stagnation += 1

        history_best.append(best_fit)
        history_mean.append(float(np.mean(fitnesses)))

        if verbose:
            print(f"      [{label}] gen {gen + 1:2d}/{cfg.n_generations}  "
                  f"best={best_fit:.4f}  mean={history_mean[-1]:.4f}  "
                  f"stag={stagnation}  ({time.time() - t_gen:.1f}s)", flush=True)

        if stagnation >= cfg.early_stopping_patience:
            if verbose:
                print(f"      [{label}] early stop at gen {gen + 1}", flush=True)
            break

    selected = [feature_names[i] for i, b in enumerate(best_mask) if b == 1]
    return GAResult(
        best_mask=best_mask, best_fitness=best_fit,
        history_best=history_best, history_mean=history_mean,
        selected_features=selected, generations_run=gens_run,
    )


# ============================================================================
# LIME explanations + fidelity (paper Section 3.7, Eq. 12-17)
# ============================================================================

def _import_lime():
    """Lazy import so the module can be loaded without lime installed."""
    from lime.lime_tabular import LimeTabularExplainer  # noqa
    return LimeTabularExplainer


def explain_instance(model, X_train: np.ndarray, x: np.ndarray,
                     feature_names: list[str], class_names=("benign", "malignant"),
                     num_features: int = 10, num_samples: int = 5000) -> dict:
    """Generate a LIME explanation for a single instance."""
    LimeTabularExplainer = _import_lime()
    explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=list(class_names),
        discretize_continuous=True,
        random_state=42,
    )
    pred_proba = model.predict_proba(x.reshape(1, -1))[0]
    pred_label = int(np.argmax(pred_proba))
    exp = explainer.explain_instance(
        x, model.predict_proba,
        num_features=num_features, num_samples=num_samples,
        labels=(pred_label,),
    )
    contributions = exp.as_list(label=pred_label)
    return {
        "predicted_label": int(pred_label),
        "predicted_class": class_names[pred_label],
        "probabilities": {class_names[i]: float(p) for i, p in enumerate(pred_proba)},
        "contributions": [{"feature": f, "weight": float(w)} for f, w in contributions],
        "intercept": float(exp.intercept[pred_label]),
        "local_pred": float(exp.local_pred[0]) if hasattr(exp, "local_pred") else None,
    }


def fidelity_score(model, X_train: np.ndarray, X_test: np.ndarray,
                   feature_names: list[str], n_samples: int = 50,
                   num_lime_samples: int = 1500, seed: int = 42) -> float:
    """
    Empirical LIME fidelity (paper Eq. 17): proportion of test instances where
    the LIME local surrogate's class prediction matches the black-box model's.

    Uses a random subset of `n_samples` test instances to keep runtime sane.
    """
    LimeTabularExplainer = _import_lime()
    rng = np.random.default_rng(seed)
    if n_samples >= len(X_test):
        idxs = np.arange(len(X_test))
    else:
        idxs = rng.choice(len(X_test), size=n_samples, replace=False)

    explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=["benign", "malignant"],
        discretize_continuous=True,
        random_state=seed,
    )

    matches = 0
    for i in idxs:
        x = X_test[i]
        bb_pred = int(np.argmax(model.predict_proba(x.reshape(1, -1))[0]))
        exp = explainer.explain_instance(
            x, model.predict_proba,
            num_features=min(10, X_test.shape[1]),
            num_samples=num_lime_samples,
            labels=(bb_pred,),
        )
        # exp.local_pred is the surrogate's predicted probability for the chosen label.
        # Match if local_pred > 0.5 (i.e. surrogate also thinks this is the bb_pred class).
        local_p = float(exp.local_pred[0]) if hasattr(exp, "local_pred") else 0.5
        if local_p >= 0.5:
            matches += 1
    return matches / len(idxs)


# ============================================================================
# Convenience: end-to-end evaluation
# ============================================================================

def cv_accuracy(model_factory: Callable, X: np.ndarray, y: np.ndarray,
                cv_folds: int = 5, seed: int = 42) -> tuple[float, float]:
    """Return (mean, std) accuracy across stratified CV folds."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scores = []
    for tr, va in skf.split(X, y):
        m = model_factory()
        m.fit(X[tr], y[tr])
        scores.append(m.score(X[va], y[va]))
    return float(np.mean(scores)), float(np.std(scores))


def evaluate_on_test(model_factory: Callable, X_train: np.ndarray, y_train: np.ndarray,
                     X_test: np.ndarray, y_test: np.ndarray):
    """Train on full train set, evaluate on held-out test set. Returns (model, accuracy)."""
    m = model_factory()
    m.fit(X_train, y_train)
    return m, float(m.score(X_test, y_test))
