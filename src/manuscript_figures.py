"""Figures for the manuscript that are not produced by analysis.py.

  fig_architecture.png   Fig. 1  InformerGP architecture with tensor shapes
  fig_workflow.png       Fig. 2  data and evaluation workflow
  fig_data_series.png    Fig. 3  observed hourly series, gaps and partitions
  fig_acf.png            Fig. 4  ACF of the STL components (training + validation hours)
  fig_boxplots.png       Fig. 5  sea level by day of week and hour of day
  fig_input_length.png   Fig. 11 validation RMSE vs input length (results/obs/sens_len.jsonl)

usage: python src/manuscript_figures.py DATA.xlsx RESULTS_DIR OUT_DIR
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import T1, T2, T3, COLUMN

data, res, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_excel(data, sheet_name="Hour")
y = d[COLUMN].astype(float).values
t = pd.DatetimeIndex(d["UTC"])
DPI = 300


def box(ax, x, y_, w, h, txt, fc="#ffffff", ec="#333333", fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y_), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y_ + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, txt=None, side="right"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", shrinkA=0, shrinkB=0))
    if txt:
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(xm + (0.08 if side == "right" else -0.08), ym, txt, fontsize=6.5, color="#1b4f72",
                ha="left" if side == "right" else "right", va="center", style="italic")


fig, ax = plt.subplots(figsize=(7.2, 6.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 11.4); ax.axis("off")
ENC, GPC, DEC, OUT = "#e8f1fa", "#fdf2e0", "#eaf5ea", "#f4e9f5"
FS = 6.2


def line(pts, head=True, c="#333333", ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=c, lw=0.9, ls=ls) if not head else None
    if head:
        ax.plot(xs[:-1], ys[:-1], color=c, lw=0.9, ls=ls)
        ax.plot([xs[-2], xs[-1]], [ys[-2], ys[-1]], color=c, lw=0.9, ls=ls)
        ax.annotate("", (xs[-1], ys[-1]), (xs[-2], ys[-2]), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=c, ls=ls))


def lab(x_, y_, s_, ha="left"):
    ax.text(x_, y_, s_, fontsize=6.2, color="#1b4f72", style="italic", ha=ha, va="center")


for xx, txt in [(0.2, "Informer encoder"), (4.4, "GP latent layer"), (8.2, "GP prior and KL term")]:
    ax.text(xx, 11.15, txt, fontsize=8, weight="bold", color="#444")
ax.text(0.2, 3.95, "Informer decoder", fontsize=8, weight="bold", color="#444")
box(ax, 0.2, 9.9, 3.2, 0.9, "Encoder input $X_{enc}$\nlast L = 96 h of sea level", ENC, fs=FS)
box(ax, 0.2, 8.3, 3.2, 0.9, "Embedding\nConv1D (k = 3)\n+ positional encoding", ENC, fs=FS)
box(ax, 0.2, 6.4, 3.2, 1.3, "Encoder × 4\nProbSparse attention, 2 heads\nfeed-forward (GELU, 256)\nresidual + layer norm", ENC, fs=FS)
line([(1.8, 9.9), (1.8, 9.2)]); lab(1.9, 9.55, "B×96×1")
line([(1.8, 8.3), (1.8, 7.7)]); lab(1.9, 8.0, "B×96×64")
box(ax, 4.6, 6.4, 2.6, 1.3, "Linear heads\n$\\mu_c(\\mathbf{H})$, $\\ln s_c(\\mathbf{H})$\n($\\ln s$ clipped to [−5, 2])", GPC, fs=FS)
line([(3.4, 7.05), (4.6, 7.05)]); lab(4.0, 7.3, "B×96×64", ha="center")
box(ax, 4.6, 4.3, 2.6, 1.5, "Reparameterized\nsample\n$\\mathbf{z}_{:,c} = \\mu_c + s_c \\odot (\\mathbf{L}_K\\varepsilon)$\n$\\varepsilon \\sim \\mathcal{N}(0, I)$", GPC, fs=FS)
line([(5.9, 6.4), (5.9, 5.8)]); lab(6.0, 6.1, "B×96×16 (μ, s)")
box(ax, 0.2, 4.5, 3.2, 1.2, "Latent fusion\n$\\tilde{\\mathbf{H}} = \\mathbf{H} + \\mathbf{z}\\mathbf{W}_z$", GPC, fs=FS)
line([(1.8, 6.4), (1.8, 5.7)])
line([(4.6, 5.1), (3.4, 5.1)]); lab(4.0, 5.35, "B×96×16", ha="center")
box(ax, 8.2, 8.7, 3.6, 2.1, "GP prior on each latent channel\n$k(\\tau,\\tau')$: periodic ($p$ = 12.42 h)\n+ squared exponential\n+ jitter 0.05\n$\\mathbf{K}$: 96×96, $\\mathbf{L}_K$ = chol($\\mathbf{K}$)", GPC, fs=FS)
box(ax, 8.2, 6.4, 2.9, 1.3, "KL[$q(\\mathbf{z}\\,|\\,\\mathbf{H})$ ‖ $p(\\mathbf{z})$]\nclosed form, λ = 10⁻³\n(Eq. 10)", GPC, fs=FS)
line([(7.2, 7.05), (8.2, 7.05)])
line([(9.65, 8.7), (9.65, 7.7)])
line([(11.5, 8.7), (11.5, 5.1), (7.2, 5.1)]); lab(9.2, 5.35, "$\\mathbf{L}_K$", ha="center")
box(ax, 0.2, 1.6, 3.2, 1.0, "Decoder input $X_{dec}$\n48 h history + 24 placeholders", DEC, fs=FS)
box(ax, 4.4, 1.3, 3.0, 1.9, "Decoder × 1\nmasked self-attention\ncross-attention to $\\tilde{\\mathbf{H}}$\nfeed-forward", DEC, fs=FS)
line([(3.4, 2.1), (4.4, 2.1)]); lab(3.9, 2.35, "B×72×64", ha="center")
line([(1.8, 4.5), (1.8, 3.65), (5.9, 3.65), (5.9, 3.2)]); lab(2.0, 3.4, "$\\tilde{\\mathbf{H}}$: B×96×64")
box(ax, 8.2, 2.2, 3.6, 1.1, "Gaussian heads, h = 1, …, 24\n$\\mu_h$, $\\ln\\sigma_h^2$\n($\\ln\\sigma^2$ clipped to [−7, 5])", OUT, fs=FS)
line([(7.4, 2.75), (8.2, 2.75)]); lab(7.8, 3.05, "B×24", ha="center")
box(ax, 8.2, 0.1, 3.6, 1.5, "Prediction: S = 30 latent samples\n$\\hat\\mu_h$, $\\hat\\sigma_h^2$ (Eqs. 11–12)\nintervals $\\hat\\mu_h \\pm z_{1-\\alpha/2}\\,\\hat\\sigma_h$", OUT, fs=FS)
line([(10.0, 2.2), (10.0, 1.6)])
box(ax, 4.4, 0.1, 3.0, 0.95, "Training loss\nβ-NLL (β = 0.5) + λ·KL\n(Eqs. 9–10)", "#f4f4f4", fs=6.4)
line([(8.2, 2.4), (7.4, 0.5)], c="#888888", ls="--")
ax.text(0.2, 0.5, "B: batch size; τ: encoder time step;\nc = 1, …, $d_z$ ($d_z$ = 16)", fontsize=6.2, color="#444", va="center")
fig.savefig(f"{out}/fig_architecture.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)

steps = [("Raw data", "IOC SLSMF station koli\n1-min radar sea level\nyear 2025"),
         ("Quality control", "spike removal\nhourly means (≥ 30 min)\nno imputation"),
         ("Chronological split", "by forecast target hour\n5,694 / 1,314 / 1,752 h\n(train / val. / test)"),
         ("Pre-processing", "scaler fitted on\ntraining hours only;\nfully observed windows"),
         ("Model selection", "validation RMSE only\ntuning seed 42\n≤ 50 epochs"),
         ("Final models", "refit on train + val.\nfor the best epoch\nseeds 41–50"),
         ("Test evaluation", "common test windows\npoint and probabilistic\nmetrics"),
         ("Statistical tests", "Wilcoxon over seeds\nDiebold–Mariano\n(Newey–West)")]
COLS = ["#e8f1fa", "#e8f1fa", "#fdf2e0", "#fdf2e0", "#eaf5ea", "#eaf5ea", "#f4e9f5", "#f4e9f5"]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.set_xlim(0, 4); ax.set_ylim(0, 2.05); ax.axis("off")
for i, (h, s_) in enumerate(steps):
    r, c = divmod(i, 4)
    c = c if r == 0 else 3 - c
    x0, y0 = 0.06 + c, 1.12 - r * 1.07
    box(ax, x0, y0, 0.8, 0.86, "", COLS[i])
    ax.text(x0 + 0.4, y0 + 0.69, f"{i + 1}. {h}", ha="center", va="center", fontsize=6.6, weight="bold")
    ax.text(x0 + 0.4, y0 + 0.33, s_, ha="center", va="center", fontsize=6.3)
    if i < 7:
        if i == 3:
            ax.annotate("", (x0 + 0.4, y0 - 0.21), (x0 + 0.4, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333"))
        elif r == 0:
            ax.annotate("", (x0 + 1.0, y0 + 0.43), (x0 + 0.8, y0 + 0.43), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333"))
        else:
            ax.annotate("", (x0 - 0.2, y0 + 0.43), (x0, y0 + 0.43), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333"))
fig.savefig(f"{out}/fig_workflow.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 2.6))
ax.plot(t, y, color="k", lw=0.25)
for (a, b), lab, c in zip([(0, T1), (T1, T2), (T2, T3)], ["Training", "Validation", "Test"], ["#e8f1fa", "#fdf2e0", "#eaf5ea"]):
    ax.axvspan(t[a], t[b - 1], color=c, zorder=0)
    ax.text(t[(a + b) // 2], np.nanmax(y) + 0.05, lab, ha="center", fontsize=8)
miss = ~np.isfinite(y)
ax.scatter(t[miss], np.full(miss.sum(), np.nanmin(y) - 0.06), marker="|", s=6, color="#c0392b", lw=0.4, label="missing hour")
ax.set_ylabel("Sea level (m, sensor reference)"); ax.set_ylim(np.nanmin(y) - 0.12, np.nanmax(y) + 0.15)
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(f"{out}/fig_data_series.png", dpi=DPI); plt.close(fig)

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf
yi = pd.Series(y[:T2]).interpolate(limit_direction="both").values
stl = STL(yi, period=25, robust=True).fit()
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.0), sharex=True)
for a, (n, s) in zip(ax.ravel(), [("(a) observed series", yi), ("(b) trend", stl.trend), ("(c) seasonal (25 h)", stl.seasonal),
                                  ("(d) remainder", stl.resid)]):
    r = acf(s, nlags=24 * 15, fft=True)
    a.vlines(range(len(r)), 0, r, color="#1b6ca8", lw=0.6); a.axhline(0, color="k", lw=0.5)
    a.axhline(1.96 / np.sqrt(len(s)), color="#c0392b", lw=0.5, ls="--"); a.axhline(-1.96 / np.sqrt(len(s)), color="#c0392b", lw=0.5, ls="--")
    a.set_title(n, fontsize=8, loc="left")
for a in ax[1]:
    a.set_xlabel("Lag (h)")
fig.tight_layout(); fig.savefig(f"{out}/fig_acf.png", dpi=DPI); plt.close(fig)

wib = pd.DatetimeIndex(d["WIB"])[:T2]
s = pd.Series(y[:T2], index=wib).dropna()
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 2.4]))
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
ax[0].boxplot([s[s.index.day_of_week == i].values for i in range(7)], tick_labels=days, showfliers=False,
              medianprops=dict(color="#c0392b"), widths=0.6)
ax[0].set_ylabel("Sea level (m)"); ax[0].set_title("(a) day of week", fontsize=8, loc="left")
ax[1].boxplot([s[s.index.hour == h].values for h in range(24)], tick_labels=[str(h) for h in range(24)], showfliers=False,
              medianprops=dict(color="#c0392b"), widths=0.6)
ax[1].set_xlabel("Hour of day (WIB)"); ax[1].set_title("(b) hour of day", fontsize=8, loc="left")
for a in ax:
    a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(f"{out}/fig_boxplots.png", dpi=DPI); plt.close(fig)

sl = pd.DataFrame([json.loads(l) for l in open(f"{res}/sens_len.jsonl")])
sl["rmse"] = [v["RMSE"] for v in sl["val"]]
fig, ax = plt.subplots(figsize=(4.2, 2.8))
for k, c in [("InformerGP", "#1b6ca8"), ("LSTM", "#d1495b")]:
    q = sl[sl.kind == k].sort_values("L")
    ax.plot(q.L, q.rmse, "o-", color=c, label=k, lw=1.2, ms=4)
ax.set_xscale("log"); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xticks([24, 48, 96, 168, 336]); ax.set_xticklabels(["24", "48", "96", "168", "336"])
ax.set_xlabel("Input length L (h)"); ax.set_ylabel("Validation RMSE (m)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{out}/fig_input_length.png", dpi=DPI); plt.close(fig)
from scipy import stats as _st
A = f"{res}/analysis"
rg = pd.read_csv(f"{A}/per_seed_InformerGP.csv").set_index("seed")["RMSE"]
rl = pd.read_csv(f"{A}/per_seed_LSTM.csv").set_index("seed")["RMSE"]
sd_ = rg.index.intersection(rl.index); rg, rl = rg.loc[sd_], rl.loc[sd_]
w = _st.wilcoxon(rg, rl, alternative="two-sided", method="exact")
print(f"InformerGP mean={rg.mean():.4f} sd={rg.std():.4f} median={rg.median():.4f} min={rg.min():.4f} max={rg.max():.4f}")
print(f"LSTM       mean={rl.mean():.4f} sd={rl.std():.4f} median={rl.median():.4f} min={rl.min():.4f} max={rl.max():.4f}")
print(f"Wilcoxon signed-rank: W={w.statistic:.1f}, p={w.pvalue:.5f}; median difference (IGP - LSTM) {np.median(rg - rl):.4f}")
fig, ax = plt.subplots(figsize=(3.6, 3.4))
cols = ["#1b6ca8", "#d1495b"]
bp = ax.boxplot([rg.values, rl.values], positions=[1, 2], widths=0.5, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.4))
for b_, c in zip(bp["boxes"], cols):
    b_.set_facecolor(c); b_.set_alpha(0.35); b_.set_edgecolor(c)
jit = np.random.default_rng(0).uniform(-0.08, 0.08, (2, len(rg)))
for i, v in enumerate([rg.values, rl.values], 1):
    ax.scatter(i + jit[i - 1], v, s=16, color="#333333", alpha=0.75, zorder=3)
    ax.scatter(i, v.mean(), marker="D", s=30, color="white", edgecolor="black", zorder=4)
top = max(rg.max(), rl.max()); hgt = 0.06 * (top - min(rg.min(), rl.min()))
ax.plot([1, 1, 2, 2], [top + hgt, top + 2 * hgt, top + 2 * hgt, top + hgt], color="black", lw=0.9)
ax.text(1.5, top + 2.3 * hgt, f"Wilcoxon p = {w.pvalue:.4f}", ha="center", va="bottom", fontsize=8.5)
ax.set_ylim(top=top + 4 * hgt)
ax.set_xticks([1, 2]); ax.set_xticklabels(["InformerGP", "LSTM"])
ax.set_ylabel("Test RMSE (m)"); ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{out}/fig_wilcoxon.png", dpi=DPI); plt.close(fig)
print("figures written to", out)
