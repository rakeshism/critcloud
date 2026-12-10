"""Colour figures for the FGCS version. Reads the repo result CSVs and the new theory-check CSVs.
Usage: python make_figs.py <repo-results-dir> <theory-results-dir> <out-dir>"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

R, T, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)

# validated categorical palette (fixed order) and text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f1f6fd", "#9cc3f0", "#257de0", "#0b3d7a"])

plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8, "lines.linewidth": 1.5, "lines.markersize": 4.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def nice(m):
    return (m.replace("(0.5)", "").replace("GameTheory(CRITIC,BWM)", "Game theory")
             .replace("Oracle (best linear)", "Best-linear oracle").replace("BWM+", "BWM + ")
             .replace("CRITCLOUD(0.25)", "CRITCLOUD (α=0.25)").replace("CRITCLOUD(0.75)", "CRITCLOUD (α=0.75)")
             .replace("Naive-oracle (theta/copies)", "Naive oracle"))


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


# ---------- Fig: circularity (recoloured scatter)
d = pd.read_csv(f"{R}/T6_circularity.csv", index_col=0)
fig, ax = plt.subplots(figsize=(3.49, 2.7))
cc = ["#ec4647" if "CRITCLOUD" in m else C[0] for m in d.index]
ax.scatter(d["L2_to_equal"], d["tau_vs_Equal"], s=28, c=cc, edgecolor="white", linewidth=1.2, zorder=3)
b = np.polyfit(d["L2_to_equal"], d["tau_vs_Equal"], 1)
xs = np.linspace(d["L2_to_equal"].min(), d["L2_to_equal"].max(), 50)
ax.plot(xs, np.polyval(b, xs), color=INK2, lw=1.2, ls="--", zorder=2)
for m, r in d.iterrows():
    ax.annotate(nice(m), (r["L2_to_equal"], r["tau_vs_Equal"]), fontsize=6, color=INK,
                xytext=(4, 2), textcoords="offset points")
ax.text(0.97, 0.95, "Spearman ρ = −0.92", transform=ax.transAxes, ha="right", va="top", color=INK, fontsize=7)
ax.set_xlabel("Distance from equal weights (L2)"); ax.set_xlim(0.09, 0.56)
ax.set_ylabel("Kendall τ with Equal-TOPSIS ranking")
save(fig, "fig_circularity")

# ---------- Fig: tau by redundancy (grouped bars, recoloured)
s = pd.read_csv(f"{R}/S2_tau_by_structure.csv", index_col=[0, 1])
sel = ["BWM", "CRITCLOUD(0.5)", "BWM+Equal(0.5)", "CRITIC", "Equal", "OPTCLOUD"]
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True)
w = 0.13
for ax, th, title in zip(axes, ["dirichlet", "uniform"], ["(a) Heterogeneous preferences", "(b) Uniform preferences"]):
    dd = s.loc[th].reindex(["none", "moderate", "high"])[sel]
    x = np.arange(3)
    for k, m in enumerate(sel):
        ax.bar(x + (k - 2.5) * w, dd[m], width=w * 0.9, color=C[k], label=nice(m), zorder=3)
    ax.set_xticks(x, ["None", "Moderate", "High"]); ax.set_title(title, color=INK)
    ax.set_xlabel("Redundancy level"); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Mean Kendall τ to true ranking")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6)
fig.tight_layout(rect=(0, 0.09, 1, 1)); save(fig, "fig_tau_by_redundancy")

# ---------- Fig: accuracy vs judgment noise (recoloured lines)
n = pd.read_csv(f"{R}/S6_pref_noise.csv", index_col=0)
fig, ax = plt.subplots(figsize=(3.49, 2.9))
spec = [("BWM", C[1], "o", "-"), ("CRITCLOUD(0.5)", C[0], "s", "-"), ("BWM+Equal(0.5)", C[2], "^", "--"),
        ("AHP", C[6], "D", "-."), ("CRITIC", C[3], "v", ":"), ("Oracle (best linear)", INK2, None, "-")]
for m, col, mk, ls in spec:
    ax.plot(n.index, n[m], color=col, marker=mk, ls=ls, lw=1.6, ms=4.5, label=nice(m))
ax.set_xlabel("Judgment noise σ"); ax.set_ylabel("Kendall τ to true ranking")
ax.set_xticks(n.index); ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
save(fig, "fig_pref_noise")

# ---------- Fig: alpha trade-off on QWS (two-panel, no dual axis)
a = pd.read_csv(f"{R}/A1_alpha_tradeoff_qws.csv")
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.2))
axes[0].plot(a["alpha"], a["tau_to_user_BWM"], color=C[0], marker="o", ms=3)
axes[0].set_ylabel("τ with user's BWM ranking"); axes[0].set_title("(a) Fidelity to the user")
axes[1].plot(a["alpha"], a["top1_stable_%"], color=C[1], marker="s", ms=3)
axes[1].set_ylabel("Same best provider (%)"); axes[1].set_title("(b) Stability under ±1 BWM errors")
for ax in axes:
    ax.axvline(0.5, color=INK2, ls=":", lw=1); ax.set_xlabel("α (0 = BWM only, 1 = CRITIC only)")
save(fig, "fig_alpha_tradeoff")

# ---------- NEW Fig: radar chart of QWS weights
W = pd.read_csv(f"{R}/T2_weights.csv", index_col=0)
W = W.loc[[i for i in W.index if i != "HHI"]]
crit = list(W.index)
ang = np.linspace(0, 2 * np.pi, len(crit), endpoint=False).tolist(); ang += ang[:1]
fig, ax = plt.subplots(figsize=(3.49, 3.5), subplot_kw=dict(polar=True))
for m, col, ls in [("Entropy", C[3], "-"), ("CRITIC", C[2], "-"), ("BWM", C[1], "-"), ("CRITCLOUD(0.5)", C[0], "-"),
                   ("Equal", INK2, "--")]:
    v = W[m].tolist(); v += v[:1]
    ax.plot(ang, v, color=col, lw=1.5, ls=ls, label=nice(m))
    if m == "CRITCLOUD(0.5)":
        ax.fill(ang, v, color=col, alpha=0.12)
ax.set_xticks(ang[:-1], crit, color=INK); ax.set_rlabel_position(90)
ax.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5]); ax.tick_params(axis="y", labelsize=5.5, colors=INK2)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3)
save(fig, "fig_weights_radar")

# ---------- NEW Fig: forest plot of paired differences
U = pd.read_csv(f"{R}/U1_pairwise_ci.csv")
keep = ["BWM+Equal(0.5)", "AHP", "CRITIC-AHP", "Oracle (best linear)", "BWM", "GameTheory(CRITIC,BWM)",
        "BWM+Mahalanobis-TOPSIS", "OPTCLOUD", "CRITIC", "Equal", "CRITIC-DEMATEL"]
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), sharey=True)
for ax, th, title, col in zip(axes, ["dirichlet", "uniform"], ["(a) Heterogeneous preferences", "(b) Uniform preferences"], [C[0], C[1]]):
    u = U[U.theta == th].set_index("vs").reindex(keep)
    y = np.arange(len(keep))[::-1]
    ax.axvspan(-0.01, 0.01, color="#eef3fb", zorder=1)
    ax.axvline(0, color=INK2, lw=1, zorder=2)
    ax.errorbar(u.mean_diff, y, xerr=[u.mean_diff - u.ci_lo, u.ci_hi - u.mean_diff], fmt="o", color=col,
                ms=4.5, capsize=2.5, lw=1.2, zorder=3)
    ax.set_yticks(y, [nice(k) for k in keep]); ax.set_title(title)
    ax.set_xlabel("Δτ = CRITCLOUD − method (95% CI)"); ax.grid(axis="y", visible=False)
axes[0].text(0.013, len(keep) - 1.35, "shaded band:\n±0.01 margin", fontsize=5.8, color=INK2, ha="left", va="top")
fig.tight_layout(); save(fig, "fig_forest")

# ---------- NEW Fig: heat map of tau (methods x condition)
S = s.T.copy()
S.columns = [f"{'Het.' if a=='dirichlet' else 'Uni.'} {b}" for a, b in S.columns]
order = ["Het. none", "Het. moderate", "Het. high", "Uni. none", "Uni. moderate", "Uni. high"]
S = S[order]
fr = pd.read_csv(f"{R}/S5_friedman_mean_ranks.csv", index_col=0)
S = S.loc[fr.sort_values("dirichlet").index.intersection(S.index)]
fig, ax = plt.subplots(figsize=(3.49, 4.3))
im = ax.imshow(S.values, cmap=BLUES, aspect="auto", vmin=0.25, vmax=0.56)
for i in range(S.shape[0]):
    for j in range(S.shape[1]):
        v = S.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.6, color="white" if v > 0.47 else INK)
ax.set_xticks(range(6), [o.replace(" ", "\n") for o in order], fontsize=6)
ax.set_yticks(range(S.shape[0]), [nice(m) for m in S.index], fontsize=6)
ax.grid(False); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
ax.axvline(2.5, color="white", lw=3)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_label("Mean Kendall τ", color=INK); cb.ax.tick_params(labelsize=6)
cb.outline.set_visible(False)
save(fig, "fig_tau_heatmap")

# ---------- NEW Fig: stability with Wilson CIs (horizontal bars, single column)
P = pd.read_csv(f"{R}/U3_perturbation_ci.csv")
meths = ["CRITCLOUD(0.75)", "CRITCLOUD(0.5)", "BWM+Equal(0.5)", "GameTheory(CRITIC,BWM)", "CRITCLOUD(0.25)",
         "BWM+Mahalanobis-TOPSIS", "BWM"]
meths = [m for m in meths if m in set(P.method)][::-1]
fig, ax = plt.subplots(figsize=(3.49, 2.9))
y = np.arange(len(meths)); h = 0.38
for k, (dl, col) in enumerate([(1, C[0]), (2, C[1])]):
    p = P[P.delta == dl].set_index("method").reindex(meths)
    ax.barh(y + (0.5 - k) * h, p.pct, height=h * 0.9, color=col, label=f"δ = {dl}", zorder=3)
    ax.errorbar(p.pct, y + (0.5 - k) * h, xerr=[p.pct - p.ci_lo, p.ci_hi - p.pct], fmt="none",
                ecolor=INK, capsize=1.8, lw=0.8, zorder=4)
ax.set_yticks(y, [nice(m) for m in meths]); ax.set_xlabel("Same best provider (%)")
ax.set_xlim(50, 102); ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
save(fig, "fig_stability")

# ---------- NEW Fig: best alpha heat map
A3 = pd.read_csv(f"{R}/A3_best_alpha_by_noise_redundancy.csv")
M = A3.pivot(index="structure", columns="sigma", values="best_alpha").reindex(["none", "moderate", "high"])
G = A3.assign(g=A3["tau_at_best"] - A3["tau_BWM_only(a=0)"]).pivot(index="structure", columns="sigma", values="g").reindex(["none", "moderate", "high"])
fig, ax = plt.subplots(figsize=(3.49, 2.0))
im = ax.imshow(M.values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
for i in range(3):
    for j in range(4):
        v = M.values[i, j]
        ax.text(j, i, f"α* = {v:.1f}\n(+{G.values[i, j]:.3f})", ha="center", va="center", fontsize=6.3,
                color="white" if v > 0.5 else INK)
ax.set_xticks(range(4), [f"σ = {c}" for c in M.columns]); ax.set_yticks(range(3), ["None", "Moderate", "High"])
ax.set_xlabel("Judgment noise"); ax.set_ylabel("Redundancy"); ax.grid(False); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("Best α", color=INK); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6)
save(fig, "fig_alpha_heatmap")

# ---------- NEW Fig: RIE decomposition bubble chart
D = pd.read_csv(f"{R}/R1_rie_decomposition.csv", index_col=0)
fig, ax = plt.subplots(figsize=(3.49, 2.7))
ax.scatter(D["N_eff=1/HHI"], D["WMR"], s=D["RIE"] * 2600, color=C[0], alpha=0.55, edgecolor="white", lw=1.5, zorder=3)
for m, r in D.iterrows():
    off = {"Equal": (0, 20), "Entropy": (0, -22), "MEREC": (0, -22), "BWM": (-38, -6), "CRITIC": (-22, -26),
           "SD": (0, 22), "CRITCLOUD(0.5)": (34, -22)}.get(m, (0, -22))
    ax.annotate(f"{nice(m)}\nRIE={r['RIE']:.3f}", (r["N_eff=1/HHI"], r["WMR"]), fontsize=5.6, color=INK,
                ha="center", va="center", xytext=off, textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=0, shrinkB=4))
ax.set_xlabel("Effective number of criteria, N_eff = 1/HHI"); ax.set_ylabel("Weighted Mean Redundancy (WMR)")
ax.set_xlim(1.8, 10); ax.set_ylim(0.04, 0.17)
save(fig, "fig_rie_bubble")

# ---------- NEW Fig: theory check (two panels)
th = pd.read_csv(f"{T}/S1_shrinkage_theory_check.csv")
cv = pd.read_csv(f"{T}/S1_shrinkage_curves.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
ax = axes[0]
sub = cv[(cv.design == "per_criterion") & (cv.redundancy == "moderate") & (cv.target == "critic")]
for sg, col in [(0.0, C[0]), (1.0, C[1])]:
    for rk, ls, mk in [("SAW", "--", "o"), ("TOPSIS", "-", "s")]:
        q = sub[(sub.sigma == sg) & (sub.ranker == rk)].sort_values("alpha")
        ax.plot(q.alpha, q.tau, color=col, ls=ls, marker=mk, ms=3.2, lw=1.5, label=f"{rk}, σ = {sg}")
        bi = q.tau.idxmax(); ax.plot(q.alpha[bi], q.tau[bi], marker="*", ms=10, color=col, mec="white", zorder=5)
ax.set_xlabel("α"); ax.set_ylabel("Mean Kendall τ to true ranking")
ax.set_title("(a) Accuracy along α (moderate redundancy, star = best α)")
ax.legend(ncol=2, loc="lower center")
ax = axes[1]
pc = th[th.design == "per_criterion"]
ax.plot([0, 0.8], [0, 0.8], color=INK2, lw=1, ls=":", zorder=1)
jit = {"none": -0.015, "moderate": 0.0, "high": 0.015}
for red, mk in [("none", "o"), ("moderate", "s"), ("high", "^")]:
    q = pc[pc.redundancy == red]
    ax.scatter(q.critic_alpha_lin + jit[red], q.critic_alpha_saw, marker=mk, s=30, color=C[0], edgecolor="white", zorder=3,
               label=f"SAW, {red}")
    ax.scatter(q.critic_alpha_lin + jit[red], q.critic_alpha_tau, marker=mk, s=30, color=C[1], edgecolor="white", zorder=3,
               label=f"TOPSIS, {red}")
ax.set_xlabel("Predicted best α (exact weighted-sum theory)"); ax.set_ylabel("Observed best α")
ax.set_title("(b) Predicted vs observed best α")
ax.set_xlim(-0.05, 0.8); ax.set_ylim(-0.05, 0.8)
ax.legend(ncol=2, loc="lower right", fontsize=6)
fig.tight_layout(); save(fig, "fig_theory_check")
print("done")
