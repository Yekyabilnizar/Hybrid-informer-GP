"""Stage 3: tables, statistical tests and figures from the test-set forecasts.

Reads results/<dataset>/final/{kind}_seed{seed}.npz (forecasts in metres), computes the baselines
(seasonal naive and harmonic analysis) and writes tables and figures to results/analysis.
Nothing here is used for model selection: the test set is only evaluated.

usage: python src/analysis.py DATA.xlsx results/obs/final results/obs/curves results/obs/analysis
"""
import sys, os, json, glob
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path, fdir, cdir, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import DATASET, T1, T2, T3, START_WIB, COLUMN
H = 24
LEVELS = (0.80, 0.90, 0.95)
EXTRA = os.environ.get("IGP_EXTRA_DIR")
MODELS = ["InformerGP", "Informer-G", "Informer", "InformerGP-fixp",
          "LSTM", "ProbLSTM", "DeepAR", "GRU", "DLinear"]
if len(sys.argv) > 5:
    MODELS = [m for m in MODELS if m in sys.argv[5].split(",")]
LABEL = {"InformerGP": "InformerGP", "Informer-G": "Informer + Gaussian head", "Informer": "Informer (deterministic)",
         "LSTM": "LSTM", "Naive24": "Seasonal naive (24 h)", "Naive25": "Seasonal naive (25 h)",
         "Harmonic": "Harmonic analysis (12 constituents)", "HarmonicFull": "Harmonic analysis (28 constituents)",
         "InformerGP-fixp": "InformerGP, fixed period", "ProbLSTM": "Probabilistic LSTM",
         "DeepAR": "DeepAR-style LSTM", "GRU": "GRU", "DLinear": "DLinear", "GPR": "GP regression", "SARIMA": "SARIMA"}
COL = {"InformerGP": "#1b6ca8", "Informer-G": "#7a9cc6", "Informer": "#9aa5b1", "LSTM": "#d1495b",
       "Naive24": "#edae49", "Harmonic": "#00798c", "Naive25": "#b08968", "HarmonicFull": "#2a9d8f", "InformerGP-fixp": "#3a0ca3",
       "ProbLSTM": "#f28482", "DeepAR": "#e76f51", "GRU": "#bc4749", "DLinear": "#6a994e", "GPR": "#9b5de5",
       "SARIMA": "#5f0f40"}

d = pd.read_excel(path, sheet_name="Hour")
yall = d[COLUMN].astype(float).values
time = pd.date_range(START_WIB, periods=len(yall), freq="h")
assert len(yall) == T3
OBS = DATASET == "obs"
TARGET_LABEL = "Observed (IOC koli)" if OBS else "Target"


def point(y, mu):
    e = mu - y
    return dict(RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)), MAPE=100 * np.mean(np.abs(e / y)))


def prob(y, mu, sd):
    z = (y - mu) / sd
    r = dict(NLL=np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * z ** 2),
             CRPS=np.mean(sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))))
    for lv in LEVELS:
        a = 1 - lv
        q = stats.norm.ppf(1 - a / 2)
        lo, hi = mu - q * sd, mu + q * sd
        k = int(round(lv * 100))
        r[f"PICP{k}"] = np.mean((y >= lo) & (y <= hi))
        r[f"MPIW{k}"] = np.mean(hi - lo)
        r[f"IS{k}"] = np.mean((hi - lo) + 2 / a * (lo - y) * (y < lo) + 2 / a * (y - hi) * (y > hi))
    return r


def crps_arr(y, mu, sd):
    z = (y - mu) / sd
    return sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


runs = {}
for k in MODELS:
    fs = sorted(glob.glob(f"{fdir}/{k}_seed*.npz")) or (sorted(glob.glob(f"{EXTRA}/{k}_seed*.npz")) if EXTRA else [])
    if not fs:
        continue
    R = []
    for f in fs:
        z = np.load(f)
        sd = z["sd"].reshape(z["mu"].shape) if z["sd"].size else None
        R.append(dict(seed=int(f.split("seed")[1][:-4]), mu=z["mu"].reshape(-1, H), y=z["y"].reshape(-1, H),
                      sd=None if sd is None else sd.reshape(-1, H), starts=z["starts"]))
    runs[k] = R
assert runs, "no forecasts found"
_ext = {k: np.load(f"{EXTRA}/{k}_seed0.npz") for k in ("GPR", "SARIMA") if EXTRA and os.path.exists(f"{EXTRA}/{k}_seed0.npz")}
n_own = {k: int(len(R[0]["starts"])) for k, R in runs.items()}
n_own.update({k: int(len(z["starts"])) for k, z in _ext.items()})
common = None
for st_ in [r["starts"] for R in runs.values() for r in R] + [z["starts"] for z in _ext.values()]:
    common = set(st_.tolist()) if common is None else common & set(st_.tolist())
tgt0 = np.array(sorted(common))
if not OBS:
    assert np.array_equal(tgt0, np.arange(T2, T3 - H + 1))
for R in runs.values():
    for r in R:
        keep = np.isin(r["starts"], tgt0)
        assert np.array_equal(r["starts"][keep], tgt0)
        for c in ("mu", "y", "sd"):
            if r[c] is not None:
                r[c] = r[c][keep]
        r["starts"] = tgt0
Y = runs[next(iter(runs))][0]["y"]
N = len(Y)
assert np.allclose(Y, np.stack([yall[s:s + H] for s in tgt0]), atol=1e-4)
json.dump({"n_windows": int(N), "first_target_hour": int(tgt0[0]), "last_target_hour": int(tgt0[-1]),
           "windows_per_model (before intersection)": n_own},
          open(f"{out}/eval_windows.json", "w"), indent=1)

F = {"M2": 0.0805114, "S2": 0.0833333, "N2": 0.0789992, "K1": 0.0417807, "O1": 0.0387307, "Q1": 0.0372185,
     "M4": 0.1610228, "MS4": 0.1638447, "MK3": 0.1222921, "MSf": 0.0028219, "2N2": 0.0774871, "S1": 0.0416667}
tt = np.arange(T3, dtype=float)
X = np.stack([np.ones(T3)] + [f(2 * np.pi * F[n] * tt) for n in F for f in (np.cos, np.sin)], 1)
fin = np.isfinite(yall[:T2])
beta, *_ = np.linalg.lstsq(X[:T2][fin], yall[:T2][fin], rcond=None)
harm = X @ beta
base = {}
base["Harmonic"] = dict(mu=np.stack([harm[s:s + H] for s in tgt0]),
                        sd_const=np.std(yall[:T2][fin] - harm[:T2][fin], ddof=X.shape[1]))
for lag in (24, 25):
    mu = np.stack([yall[s - lag + np.arange(H)] for s in tgt0])
    assert lag >= H
    dif = yall[lag:T2] - yall[:T2 - lag]
    base[f"Naive{lag}"] = dict(mu=mu, sd_const=np.nanstd(dif))
    assert np.isfinite(mu).all()
if DATASET in ("2025", "obs"):
    F2 = dict(F, K2=0.0835615, P1=0.0415526, MN4=0.1595106, M6=0.2415342, MU2=0.0776895, NU2=0.0792016,
              L2=0.0820236, J1=0.0432928, OO1=0.0448308, Mm=0.0015122, Ssa=0.0002282, **{"2Q1": 0.0357064},
              RHO1=0.0374209, LDA2=0.0818212, EPS2=0.0761773, M3=0.1207671, S4=0.1666667)
    F2.pop("S1")
    fr = np.array(sorted(F2.values()))
    assert np.min(np.diff(fr)) * T2 >= 1, "constituents not resolvable"
    X2 = np.stack([np.ones(T3)] + [f(2 * np.pi * F2[n] * tt) for n in F2 for f in (np.cos, np.sin)], 1)
    b2, *_ = np.linalg.lstsq(X2[:T2][fin], yall[:T2][fin], rcond=None)
    h2 = X2 @ b2
    base["HarmonicFull"] = dict(mu=np.stack([h2[s:s + H] for s in tgt0]),
                                sd_const=np.std(yall[:T2][fin] - h2[:T2][fin], ddof=X2.shape[1]))
for k in base:
    base[k]["sd"] = np.full_like(base[k]["mu"], base[k]["sd_const"])
for k, zz in _ext.items():
    keep = np.isin(zz["starts"], tgt0)
    assert np.allclose(zz["y"].reshape(-1, H)[keep], Y, atol=1e-4)
    base[k] = dict(mu=zz["mu"].reshape(-1, H)[keep], sd=zz["sd"].reshape(-1, H)[keep])

KEYS = ["RMSE", "MAE", "MAPE", "NLL", "CRPS"] + [f"{m}{int(l*100)}" for l in LEVELS for m in ("PICP", "MPIW", "IS")]
per_seed = {}
for k, R in runs.items():
    rows = []
    for r in R:
        m = point(r["y"], r["mu"])
        if r["sd"] is not None:
            m.update(prob(r["y"], r["mu"], r["sd"]))
        rows.append(dict(seed=r["seed"], **m))
    per_seed[k] = pd.DataFrame(rows).set_index("seed")
    per_seed[k].to_csv(f"{out}/per_seed_{k}.csv")
tab = []
for k, df in per_seed.items():
    row = {"Model": LABEL[k], "n": len(df)}
    for c in KEYS:
        row[c] = f"{df[c].mean():.4f} ± {df[c].std(ddof=1):.4f}" if c in df else "–"
    tab.append(row)
for k, b in base.items():
    m = point(Y, b["mu"]); m.update(prob(Y, b["mu"], b["sd"]))
    tab.append({"Model": LABEL[k], "n": 1, **{c: f"{m[c]:.4f}" for c in KEYS}})
tab = pd.DataFrame(tab)
tab.to_csv(f"{out}/table_metrics.csv", index=False)
open(f"{out}/table_metrics.md", "w").write(tab.to_markdown(index=False))


def dm_test(e1, e2, lag):
    """Diebold-Mariano on loss differentials (one per forecast origin), Newey-West variance."""
    dlt = e1 - e2
    n = len(dlt); dm = dlt - dlt.mean()
    g = [np.sum(dm[k:] * dm[:n - k]) / n for k in range(lag + 1)]
    v = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    s = dlt.mean() / np.sqrt(v / n)
    return s, 2 * (1 - stats.norm.cdf(abs(s)))


def avg_fc(k):
    """Seed-averaged forecast: mixture of the seed predictive distributions (moment matched)."""
    R = runs[k]
    mu = np.mean([r["mu"] for r in R], 0)
    if R[0]["sd"] is None:
        return mu, None
    var = np.mean([r["sd"] ** 2 + r["mu"] ** 2 for r in R], 0) - mu ** 2
    return mu, np.sqrt(var)


AV = {k: avg_fc(k) for k in runs}
for k, b in base.items():
    AV[k] = (b["mu"], b["sd"])
def make_tests(REF, SUF):
    tests = []
    mg, sg = AV[REF]
    for k in list(runs) + list(base):
        if k == REF:
            continue
        row = {"Comparison": f"{LABEL[REF]} vs {LABEL[k]}"}
        if k in per_seed:
            for c in ("RMSE", "CRPS"):
                if c in per_seed[k] and c in per_seed[REF]:
                    common = per_seed[REF].index.intersection(per_seed[k].index)
                    a, b_ = per_seed[REF][c].loc[common], per_seed[k][c].loc[common]
                    if len(common) < 2:
                        continue
                    w = stats.wilcoxon(a, b_, zero_method="wilcox", alternative="two-sided", method="exact")
                    zst = stats.norm.isf(w.pvalue / 2) * np.sign(np.median(a - b_))
                    row[f"Wilcoxon p ({c})"] = w.pvalue
                    row[f"r ({c})"] = zst / np.sqrt(len(a))
                    row[f"wins ({c})"] = f"{int(np.sum(a < b_))}/{len(a)}"
        dms = []
        by_seed = {q["seed"]: q for q in runs[k]} if k in runs else {}
        for r in runs[REF]:
            if k in runs and r["seed"] not in by_seed:
                continue
            other = by_seed[r["seed"]]["mu"] if k in runs else base[k]["mu"]
            dms.append(dm_test(np.mean((r["mu"] - Y) ** 2, 1), np.mean((other - Y) ** 2, 1), H - 1))
        dms = np.array(dms)
        row["DM per seed: median stat"] = float(np.median(dms[:, 0]))
        row["DM per seed: InformerGP better (p<0.05)"] = f"{int(np.sum((dms[:, 1] < 0.05) & (dms[:, 0] < 0)))}/{len(dms)}"
        row["DM per seed: InformerGP worse (p<0.05)"] = f"{int(np.sum((dms[:, 1] < 0.05) & (dms[:, 0] > 0)))}/{len(dms)}"
        mk, sk = AV[k]
        e1 = np.mean((mg - Y) ** 2, 1); e2 = np.mean((mk - Y) ** 2, 1)
        row["DM ensemble stat (MSE)"], row["DM ensemble p (MSE)"] = dm_test(e1, e2, H - 1)
        if sk is not None:
            c1 = np.mean(crps_arr(Y, mg, sg), 1); c2 = np.mean(crps_arr(Y, mk, sk), 1)
            row["DM ensemble stat (CRPS)"], row["DM ensemble p (CRPS)"] = dm_test(c1, c2, H - 1)
        tests.append(row)
    tests = pd.DataFrame(tests)
    tests.to_csv(f"{out}/table_tests{SUF}.csv", index=False)
    open(f"{out}/table_tests{SUF}.md", "w").write(tests.to_markdown(index=False, floatfmt=".4f"))
    return tests


tests = make_tests("InformerGP", "") if "InformerGP" in runs else []

lead = {}
for k in AV:
    mu, sd = AV[k]
    if k in runs:
        rm = np.mean([np.sqrt(np.mean((r["mu"] - r["y"]) ** 2, 0)) for r in runs[k]], 0)
        cr = (np.mean([np.mean(crps_arr(r["y"], r["mu"], r["sd"]), 0) for r in runs[k]], 0)
              if runs[k][0]["sd"] is not None else None)
    else:
        rm = np.sqrt(np.mean((mu - Y) ** 2, 0)); cr = np.mean(crps_arr(Y, mu, sd), 0)
    lead[k] = dict(RMSE=rm, CRPS=cr)
pd.DataFrame({f"{k}_{m}": v for k, dd in lead.items() for m, v in dd.items() if v is not None},
             index=pd.Index(range(1, H + 1), name="lead_h")).to_csv(f"{out}/per_lead.csv")

plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
LEADPLOT = [k for k in ("InformerGP", "Informer-G", "Informer", "LSTM", "ProbLSTM", "DeepAR", "GRU", "DLinear", "GPR",
                         "SARIMA", "Naive24", "Harmonic") if k in AV]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6))
for k in LEADPLOT:
    ax[0].plot(range(1, H + 1), lead[k]["RMSE"], color=COL[k], lw=1.4, label=LABEL[k])
    if lead[k]["CRPS"] is not None:
        ax[1].plot(range(1, H + 1), lead[k]["CRPS"], color=COL[k], lw=1.4)
for a in ax:
    a.set_yscale("log"); a.set_xticks([1, 6, 12, 18, 24])
ax[0].set(xlabel="Lead time (h)", ylabel="RMSE (m, log scale)"); ax[1].set(xlabel="Lead time (h)", ylabel="CRPS (m, log scale)")
fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.2, 1, 1)); fig.savefig(f"{out}/fig_lead_time.png", dpi=300); plt.close(fig)

nom = np.linspace(0.05, 0.95, 19)
fig, ax = plt.subplots(figsize=(3.4, 3.2))
ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--")
calib = {}
for k in AV:
    if AV[k][1] is None:
        continue
    if k in runs:
        cov = np.array([[np.mean(np.abs(r["y"] - r["mu"]) <= stats.norm.ppf(0.5 + p / 2) * r["sd"]) for p in nom]
                        for r in runs[k]])
        ax.fill_between(nom, cov.min(0), cov.max(0), color=COL[k], alpha=0.2, lw=0)
        c = cov.mean(0)
    else:
        mu, sd = AV[k]
        c = np.array([np.mean(np.abs(Y - mu) <= stats.norm.ppf(0.5 + p / 2) * sd) for p in nom])
    calib[k] = c
    ax.plot(nom, c, color=COL[k], lw=1.4, label=LABEL[k])
ax.set(xlabel="Nominal coverage", ylabel="Observed coverage", xlim=(0, 1), ylim=(0, 1))
ax.legend(frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(f"{out}/fig_calibration.png", dpi=300); plt.close(fig)
pd.DataFrame(calib, index=pd.Index(nom.round(2), name="nominal")).to_csv(f"{out}/calibration.csv")

tt_ = np.asarray(time)
if DATASET == "2025":
    Z0, Z1 = np.datetime64("2025-12-01T00:00"), np.datetime64("2025-12-11T00:00")
elif OBS:
    cnt = [np.sum((tt_[tgt0] >= tt_[a]) & (tt_[tgt0] < tt_[a] + np.timedelta64(10, "D"))) for a in tgt0]
    Z0 = tt_[tgt0[int(np.argmax(cnt))]]; Z1 = Z0 + np.timedelta64(10, "D")
else:
    Z0, Z1 = tt_[tgt0[0]], tt_[tgt0[-1] + H - 1]
fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
for i, h in enumerate((0, H - 1)):
    idx = tgt0 + h
    keep = (tt_[idx] >= Z0) & (tt_[idx] < Z1)
    idx = idx[keep]
    Yh = Y[keep]
    gap = np.r_[False, np.diff(idx) > 1]
    nan_at = lambda v: np.where(gap, np.nan, v)
    ax[i].plot(tt_[idx], nan_at(Yh[:, h]), color="k", lw=1.0, label=TARGET_LABEL)
    for k in ("InformerGP", "LSTM", "DLinear", "Naive24"):
        if k not in AV:
            continue
        mu, sd = AV[k]
        mu = mu[keep]; sd = None if sd is None else sd[keep]
        ax[i].plot(tt_[idx], nan_at(mu[:, h]), color=COL[k], lw=1.0, label=LABEL[k])
        if k == "InformerGP":
            ax[i].fill_between(tt_[idx], mu[:, h] - 1.96 * sd[:, h], mu[:, h] + 1.96 * sd[:, h],
                               color=COL[k], alpha=0.2, lw=0, label="InformerGP 95% interval")
    ax[i].set_ylabel("Sea level (m)"); ax[i].set_title(f"Lead time {h + 1} h", fontsize=9, loc="left")
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=7, ncol=5, loc="lower center")
import matplotlib.dates as mdates
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); ax[1].set_xlabel("Date (2025, WIB)")
fig.suptitle(f"{str(Z0)[:10]} to {str(Z1)[:10]}", fontsize=8, x=0.99, ha="right") if OBS else None
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f"{out}/fig_test_series.png", dpi=300); plt.close(fig)

from statsmodels.stats.diagnostic import acorr_ljungbox
diag = []
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for k in ("InformerGP", "LSTM"):
    if k not in AV:
        continue
    res = Y[:, 0] - AV[k][0][:, 0]
    lb = acorr_ljungbox(res, lags=[6, 12, 24], return_df=True)
    for lag, r in lb.iterrows():
        diag.append(dict(Model=LABEL[k], lag=lag, Q=r["lb_stat"], p=r["lb_pvalue"],
                         mean_res=res.mean(), sd_res=res.std(ddof=1), shapiro_p=stats.shapiro(res).pvalue))
    stats.probplot(res, dist="norm", plot=None)
    (osm, osr), _ = stats.probplot(res, dist="norm")
    ax[0].plot(osm, osr, ".", ms=2.5, color=COL[k], label=LABEL[k])
    ac = [1.0] + [np.corrcoef(res[:-l], res[l:])[0, 1] for l in range(1, 37)]
    ax[1].plot(range(37), ac, "-o", ms=2, lw=0.8, color=COL[k], label=LABEL[k])
ax[0].set(xlabel="Theoretical quantile", ylabel="Residual (m)", title="QQ plot, lead 1 h")
ax[1].axhline(1.96 / np.sqrt(N), color="0.6", ls="--", lw=0.8); ax[1].axhline(-1.96 / np.sqrt(N), color="0.6", ls="--", lw=0.8)
ax[1].set(xlabel="Lag (h)", ylabel="ACF", title="Residual autocorrelation, lead 1 h"); ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{out}/fig_residuals.png", dpi=300); plt.close(fig)
pd.DataFrame(diag).to_csv(f"{out}/table_ljungbox.csv", index=False)

dy = np.gradient(yall)
tg = tgt0[:, None] + np.arange(H)[None, :]
yv, dv = yall[tg], np.abs(dy[tg])
strata = {"High water (top 20%)": yv >= np.nanquantile(yall[T2:], 0.8),
          "Low water (bottom 20%)": yv <= np.nanquantile(yall[T2:], 0.2),
          "Rapid change (top 20% |dy/dt|)": dv >= np.nanquantile(np.abs(dy[T2:]), 0.8),
          "All": np.ones_like(yv, bool)}
st = []
for k in AV:
    mu, sd = AV[k]
    row = {"Model": LABEL[k]}
    for s, msk in strata.items():
        row[f"RMSE {s}"] = np.sqrt(np.mean((mu - Y)[msk] ** 2))
        if sd is not None:
            row[f"PICP95 {s}"] = np.mean((np.abs(Y - mu) <= 1.96 * sd)[msk])
    st.append(row)
pd.DataFrame(st).to_csv(f"{out}/table_strata.csv", index=False)

cf = [f"{cdir}/{k}.json" for k in MODELS if os.path.exists(f"{cdir}/{k}.json")]
if cf:
    fig, axs = plt.subplots(1, len(cf), figsize=(1.9 * len(cf) + 0.6, 2.5))
    for a, f in zip(np.atleast_1d(axs), cf):
        k = os.path.basename(f)[:-5]; h = json.load(open(f))
        a.plot(range(1, len(h["loss"]) + 1), h["loss"], color=COL.get(k, "k"), lw=1.2, label="Training")
        a.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], color=COL.get(k, "k"), lw=1.2, ls="--", label="Validation")
        a.axvline(int(np.argmin(h["val_loss"])) + 1, color="0.6", lw=0.8, ls=":")
        a.set(title=LABEL.get(k, k), xlabel="Epoch"); a.title.set_fontsize(8)
    np.atleast_1d(axs)[0].set_ylabel("Loss"); np.atleast_1d(axs)[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(f"{out}/fig_loss_curves.png", dpi=300); plt.close(fig)

rows = []
for k in AV:
    e = (AV[k][0] - Y).ravel()
    rows.append(dict(Model=LABEL[k], bias=e.mean(), sd=e.std(ddof=1), skewness=stats.skew(e),
                     excess_kurtosis=stats.kurtosis(e), max_abs=np.abs(e).max()))
pd.DataFrame(rows).to_csv(f"{out}/table_error_stats.csv", index=False)

day = np.array(time[tg.ravel()].date).reshape(tg.shape)
_g = pd.Series(yall[T2:], index=time[T2:]).groupby(time[T2:].date)
test_days = _g.agg(lambda v: v.max() - v.min())[_g.count() == 24]
spring_days = set(test_days.index[test_days >= test_days.median()])
neap_days = set(test_days.index) - spring_days
spring = np.vectorize(lambda d_: d_ in spring_days)(day)
neap = np.vectorize(lambda d_: d_ in neap_days)(day)
sn = []
for k in AV:
    mu, sd = AV[k]
    row = {"Model": LABEL[k]}
    for nm, msk in (("Spring (daily range >= median)", spring), ("Neap (daily range < median)", neap)):
        row[f"RMSE {nm}"] = np.sqrt(np.mean((mu - Y)[msk] ** 2))
        if sd is not None:
            row[f"PICP95 {nm}"] = np.mean((np.abs(Y - mu) <= 1.96 * sd)[msk])
    sn.append(row)
pd.DataFrame(sn).to_csv(f"{out}/table_spring_neap.csv", index=False)
test_days.to_csv(f"{out}/test_daily_range.csv", header=["range_m"])

pk = []
for k in AV:
    for h in (0, H - 1):
        idx = tgt0 + h
        fc = pd.Series(AV[k][0][:, h], index=time[idx]); ob = pd.Series(yall[idx], index=time[idx])
        for nm, fn in (("HW", "idxmax"), ("LW", "idxmin")):
            dh, dt = [], []
            for dday, o in ob.groupby(ob.index.date):
                if len(o) < 24:
                    continue
                f_ = fc[o.index]
                to, tf = getattr(o, fn)(), getattr(f_, fn)()
                dh.append(f_[tf] - o[to]); dt.append((tf - to).total_seconds() / 3600)
            pk.append(dict(Model=LABEL[k], lead=h + 1, event=nm, days=len(dh), height_bias=np.mean(dh),
                           height_mae=np.mean(np.abs(dh)), timing_mae_h=np.mean(np.abs(dt))))
pd.DataFrame(pk).to_csv(f"{out}/table_peaks.csv", index=False)

sp = {}
for k in runs:
    if runs[k][0]["sd"] is None:
        continue
    sp[f"{k}_SD"] = np.mean([r["sd"].mean(0) for r in runs[k]], 0)
    zz = np.concatenate([((r["y"] - r["mu"]) / r["sd"]).ravel() for r in runs[k]])
    sp[f"{k}_zmean"], sp[f"{k}_zsd"] = zz.mean(), zz.std()
pd.DataFrame({c: v for c, v in sp.items() if np.ndim(v)}, index=pd.Index(range(1, H + 1), name="lead_h")).to_csv(f"{out}/predictive_sd.csv")
json.dump({c: float(v) for c, v in sp.items() if not np.ndim(v)}, open(f"{out}/standardized_residuals.json", "w"), indent=1)

rj = f"{fdir}/runs.jsonl"
if os.path.exists(rj):
    rr = pd.DataFrame([json.loads(l) for l in open(rj)])
    rr.groupby("kind")["secs"].agg(["mean", "std", "count"]).to_csv(f"{out}/table_cost.csv")

json.dump({"harmonic_beta": dict(zip(["mean"] + [f"{n}_{c}" for n in F for c in ("cos", "sin")], beta.round(5).tolist())),
           "harmonic_amp": {n: float(np.hypot(beta[1 + 2 * i], beta[2 + 2 * i])) for i, n in enumerate(F)},
           "baseline_sd": {k: float(b.get("sd_const", np.nan)) for k, b in base.items()}},
          open(f"{out}/baselines.json", "w"), indent=1)
print(tab.to_string(index=False))
if len(tests):
    print(tests.to_string(index=False))
