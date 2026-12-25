# InformerGP for Probabilistic Sea Level Forecasting (Tanjung Priok)

Code, data and experiment logs for the IJAIN manuscript *A Hybrid Informer–Gaussian Process Framework for
Sea Level Forecasting at Tanjung Priok* (revision).

## Data (full year 2025, hourly)

Only **observed** sea level is used: IOC SLSMF station *koli*, 8,760 h, 86 % observed (gaps are not
imputed), split by target hour 5,694 / 1,314 / 1,752 h (train / validation / test). See `data/README.md`.

The protocol `docs/protocol_obs.md` was committed before any model was trained. Amendments 1 and 2 (reduced
tuning grid) were made after part of the validation results had been seen; later amendments
(3–9) are listed and dated there.

## Notebooks

| Notebook | Content |
|---|---|
| `notebooks/Kajian_Empiris_GPprior_revised.ipynb` | **Full pipeline**: data exploration, GP formulation and pseudocode, protocol, all experiments (resumable, Colab-ready), comparison methods, statistical tests, sensitivity analyses, cost and diagnostics. [Open in Colab](https://colab.research.google.com/github/Yekyabilnizar/informergp-sea-level-forecasting/blob/main/notebooks/Kajian_Empiris_GPprior_revised.ipynb) |
| `notebooks/Extra_baselines.ipynb` | Additional comparison methods requested by Reviewer A (probabilistic LSTM, DeepAR-style LSTM, GRU, DLinear, GP regression, SARIMA), one method at a time. [Open in Colab](https://colab.research.google.com/github/Yekyabilnizar/informergp-sea-level-forecasting/blob/main/notebooks/Extra_baselines.ipynb) |
| `notebooks/Kajian_Empiris_GPprior_original.ipynb` | Original notebook of the first submission, unchanged, as a record |

## Code (`src/`)

| File | Content |
|---|---|
| `dataset.py` | Data file, splits, tuning grid |
| `models.py` | InformerGP: GP prior on the latent encoder sequence, q(z\|H) = N(μ, DKD), periodic + SE kernel, closed-form KL |
| `exp.py` | Data windows (gap-aware), models (InformerGP, Informer + Gaussian head, Informer, LSTM), training with per-epoch checkpoints, metrics (RMSE, MAE, MAPE, NLL, CRPS, PICP/MPIW 80/90/95 %) |
| `manuscript_figures.py` | Manuscript figures not made by `analysis.py` (architecture, workflow, data series, ACF, boxplots) |
| `tune.py` | Stage 1: validation-only search (seed 42) |
| `final.py` | Stage 2: refit on train + validation, 10 seeds (41–50), test forecasts |
| `extra_baselines.py` | Probabilistic LSTM, DeepAR-style LSTM, GRU, DLinear, GP regression, SARIMA |
| `sens_len.py` | Input-length sensitivity (validation) |
| `curves.py`, `cost.py` | Loss curves; training and inference cost |
| `analysis.py` | All tables, figures, naive and harmonic baselines, Wilcoxon and Diebold–Mariano tests on common test windows |
| `obs_ioc_koli.py` | Download and quality control of the IOC observations |
| `run_all.py` | Job runner: `python src/run_all.py worker` (resumable, several workers in parallel), `python src/run_all.py status` |

## Reproduce

Run from the top folder of the repository (Python 3.9–3.12):

```bash
pip install -r requirements.txt
python app.py                 # all experiments, then tables, tests and figures
```

`python app.py --workers 4` runs up to four jobs at the same time, `python app.py --status` shows progress, and
`python app.py --analysis` recomputes only the tables and figures from finished results. An interrupted run
continues where it stopped when `app.py` is started again.

Results are in `results/obs/` (`tune.jsonl`, `final/`, `extra/`, `curves/`, `analysis/`, `figures/`).
`results/obs/archive_150ep/` holds the validation results of the earlier 150-epoch setting (protocol amendments 1–5).

Earlier versions (the series of the first submission and the experiments on it) were removed from the working
tree and remain in the git history.
