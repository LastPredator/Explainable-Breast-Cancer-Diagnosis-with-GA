# BC-XAI · Explainable Breast Cancer Diagnosis with Genetic Algorithm Feature Selection

## Project Summary
This project integrates Genetic Algorithms (GA) with LIME-based machine learning classifiers to achieve explainable breast cancer diagnosis. We maintained **98.25% classification accuracy** while reducing the feature count by **53%** (from 30 to 14 features) by applying GA selection to Random Forest and XGBoost on the Wisconsin Breast Cancer Diagnostic (WBCD) dataset. 

The GA converged in 14–15 out of a maximum 50 generations (CV fitness 0.978–0.984), keeping the accuracy drop under 2.5 percentage points. We also measured LIME fidelity before and after feature selection to quantify the impact on explainability. Finally, an interactive dashboard was built for side-by-side LIME comparison across any test instance.

A reproduction of:
> Ansari Z.A., Ansari M.S.H., Khan A., Pant H., Fahad S., Prasad P.V.H.
> *Explainable breast cancer diagnosis: integrating genetic algorithms with LIME-based machine learning.*
> **Evolutionary Intelligence 19:11, 2026.** DOI: `10.1007/s12065-025-01131-w`

---

## Repository Structure

Three Python entry points and one polished web dashboard:

```
bc-xai/
├── data/                          UCI Wisconsin datasets (already included)
├── frontend/static/               Editorial dashboard (HTML/CSS/JS)
├── pipeline.py                    Data + GA + classifiers + LIME
├── train.py                       Trains all models, saves results.json
├── app.py                         FastAPI server + live predictor
├── requirements.txt
└── README.md
```

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models and generate results (writes results/ artifacts the dashboard reads)
python train.py

# 3. Serve the interactive dashboard
python app.py
# -> Open http://127.0.0.1:8000 in your browser
```

The dashboard fetches precomputed metrics from `/api/results` and live predictions/LIME explanations from `/api/predict` based on user-supplied feature values.

## Architectural Details

### 1. Preprocessing & Feature Selection (`pipeline.py`)
- **Dataset Loaders:** Handles WDBC (569 samples, 30 features) and Wisconsin Original (699 samples, 9 features) datasets, including median imputation and z-score normalization.
- **Genetic Algorithm (GA):** A custom GA implementation for feature selection. Utilizes tournament selection, single-point crossover, and bit-flip mutation to find the optimal subset of features that maximize Cross-Validation accuracy. 
- **LIME Integration:** Utilizes Local Interpretable Model-agnostic Explanations (LIME) to provide local interpretability to the black-box models. Computes empirical LIME fidelity.

### 2. Training Pipeline (`train.py`)
- Conducts stratified train/test splits.
- For each of 6 classifiers (Random Forest, XGBoost, Decision Tree, SVM, KNN, Naive Bayes), it evaluates a 5-fold CV baseline on the full feature set.
- Applies GA feature selection and re-evaluates the models on the selected subset.
- Calculates empirical LIME fidelity and generates LIME explanations for representative test instances.
- Persists trained models as `.joblib` files and metrics in `results.json`.

### 3. API & Dashboard (`app.py`)
- A FastAPI application that serves the static frontend.
- Provides endpoints to fetch dataset summaries and precomputed training results.
- Endpoints for live prediction and live LIME explanation calculation utilizing the trained models and GA-selected feature subsets.

## CUDA / GPU notes

The training script auto-detects CUDA via `nvidia-smi` and, when present, runs **XGBoost on the GPU**. You'll see this at the top of the run:

```
[device] CUDA detected — XGBoost will run on GPU
```

Force the device explicitly with:

```bash
python train.py --device cuda      # error if no GPU
python train.py --device cpu       # force CPU
python train.py --device auto      # default
```

### Why only XGBoost is GPU-accelerated

Of the six classifiers in the paper, **XGBoost is the only one with native CUDA support**. The other five — Random Forest, Decision Tree, SVM, KNN, Naive Bayes — are scikit-learn estimators that have no GPU implementation. At these dataset sizes (569 and 699 samples), GPU offload via cuML typically loses to CPU sklearn anyway because of CUDA launch overhead per fit-call inside the GA's CV loop.

The bottleneck in this pipeline is the GA's `population × generations × cv_folds` training loop. XGBoost dominates that loop in CPU mode, so moving it to GPU buys you the biggest single improvement.

## Useful flags for training

```bash
python train.py --quick                     # fast smoke run (~2 min CPU)
python train.py --no-fidelity               # skip LIME fidelity (much faster)
python train.py --no-explanations           # skip LIME entirely (fastest)
python train.py --datasets wdbc             # run on one dataset only
python train.py --fidelity-n 100            # set LIME fidelity sample size
```

Default (full paper reproduction): `pop=40, gen=50, cv=5, fidelity_n=40`.
Expect ~15–25 min on CPU, ~5–10 min with CUDA-XGBoost on a recent NVIDIA card.
The slowest single step is LIME fidelity, since each call does 1500 model forward passes.

## What the dashboard shows

1. **Hero stats** — best accuracy, mean lift from GA, features dropped.
2. **Datasets** — class balance and shape of WDBC (569 × 30) and Original (699 × 9).
3. **Performance** — bar chart of CV accuracy with vs. without GA across all six classifiers, plus a Δ table.
4. **Genetic algorithm** — convergence curves (best + mean fitness per generation) and feature pickrate (% of classifiers that selected each feature).
5. **LIME explanations** — browse precomputed local surrogate explanations on held-out test instances.
6. **Live demo** — punch in feature values, pick a model, watch a fresh LIME explanation get computed by the server.

## Datasets

`data/data.csv` — Wisconsin Breast Cancer **Diagnostic**, 569 samples, 30 real-valued features (mean / standard error / worst of 10 cytological measurements). Labels: M / B. 
`data/breast-cancer-wisconsin.data` — Wisconsin Breast Cancer **Original**, 699 samples, 9 ordinal features (1–10), some `?` missing values handled by median imputation. Labels: 2 (benign) / 4 (malignant), remapped to 0/1.

Both are public UCI datasets and bundled in `data/`.

## Reproducibility

All randomness is seeded (`seed=42` in pipeline). Re-running `train.py` with the same flags produces identical models and metrics.

## License

Code under MIT. Datasets are under UCI's terms of use.
