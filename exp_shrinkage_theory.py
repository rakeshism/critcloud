"""
Shrinkage theory check (Section 4.3, Section 5.5 and Tables 13-14 of the paper).

For every simulated problem we hold the data and the user's true priorities fixed
and redraw the user's noisy BWM answers R times. This gives, per problem:
  w_ref : reference weights = best-linear oracle (Eq. 39 of the paper)
  mbar  : mean of the user's BWM weight vectors over the R redraws
  v     : judgement variance  E||w_BWM - mbar||^2
  beta  : user bias           mbar - w_ref
  b     : target bias         t - w_ref    (t = CRITIC or equal weights)
Proposition (shrinkage) predicts
  MSE(a) = ||(1-a) beta + a b||^2 + (1-a)^2 v
  a*     = (v + ||beta||^2 - <beta,b>) / (v + ||b - beta||^2), clipped to [0,1].
We compare the cell-level argmin of the predicted MSE curve with the alpha that
maximises the mean Kendall tau to the true ranking (same problems, same redraws).

Usage (from the repository folder): python exp_shrinkage_theory.py . results
Paper settings: 300 problems per cell, R = 20 repeated BWM answer sets, seed 2027 (about 20 minutes).
"""
import sys, os, time
sys.path.insert(0, sys.argv[1])
import numpy as np
import pandas as pd
from critcloud_core import normalize, critic_weights, equal_weights, bwm_weights, topsis, tau
from simulator import STRUCTURES, bwm_vectors_from_pref

OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
ALPHAS = np.round(np.arange(0, 1.0001, 0.1), 1)
FINE = np.linspace(0, 1, 101)
R = int(os.environ.get("R", 20)); PROBS = int(os.environ.get("PROBS", 300))


def problem(rng, structure, sigma, pref_mode="per_criterion", m=40, rho=0.9):
    pi = np.array(STRUCTURES[structure]); K, n = pi.max() + 1, len(pi)
    Z = rng.standard_normal((m, K)); theta = rng.dirichlet(np.ones(K)); u = Z @ theta
    Xv = rho * Z[:, pi] + np.sqrt(1 - rho ** 2) * rng.standard_normal((m, n))
    N = normalize(pd.DataFrame(Xv), cost=set())
    counts = np.bincount(pi)
    base = theta[pi] if pref_mode == "per_criterion" else theta[pi] / counts[pi]
    P = np.eye(K)[pi]
    Sx = rho ** 2 * P @ P.T + (1 - rho ** 2) * np.eye(n)
    wref = np.clip(np.linalg.solve(Sx, rho * P @ theta), 0, None); wref /= wref.sum()
    wc = critic_weights(N); we = equal_weights(n)
    WB = []
    for _ in range(R):
        p = base * np.exp(sigma * rng.standard_normal(n))
        AB, AW, b, w = bwm_vectors_from_pref(p)
        WB.append(bwm_weights(AB, AW, best=b, worst=w)[0])
    WB = np.array(WB); mbar = WB.mean(0)
    v = ((WB - mbar) ** 2).sum(1).mean() * R / (R - 1)
    beta = mbar - wref
    rec = {"v": v, "beta2": beta @ beta}
    # ranking-relevant metric: Sigma_x inner product, with the (scale-irrelevant)
    # direction of w_ref projected out. For linear scores on Gaussian criteria,
    # tau(w) = (2/pi) arcsin c(w), c(w) = w'rho P theta / (|theta| sqrt(w' Sx w)).
    Pi = np.eye(n) - np.outer(wref, wref @ Sx) / (wref @ Sx @ wref)
    M = Pi.T @ Sx @ Pi
    g = rho * P @ theta; th = np.sqrt(theta @ theta)
    def ctau(W):  # predicted Kendall tau of linear scores, rows of W
        W = np.atleast_2d(W)
        c = (W @ g) / (th * np.sqrt(np.einsum('ij,jk,ik->i', W, Sx, W)))
        return 2 / np.pi * np.arcsin(np.clip(c, -1, 1))
    E = WB - mbar
    vM = np.einsum('ij,jk,ik->i', E, M, E).mean() * R / (R - 1)
    rec["vM"] = vM; rec["beta2M"] = beta @ M @ beta
    for name, t in (("critic", wc), ("equal", we)):
        bt = t - wref
        rec[f"{name}_b2M"] = bt @ M @ bt
        rec[f"{name}_bbM"] = beta @ M @ bt
        D = (1 - FINE)[:, None] * beta + FINE[:, None] * bt
        rec[f"{name}_mseM"] = np.einsum('ij,jk,ik->i', D, M, D) + (1 - FINE) ** 2 * vM
        rec[f"{name}_ctau"] = np.array([ctau(a * t + (1 - a) * WB).mean() for a in FINE])
        rec[f"{name}_b2"] = bt @ bt
        rec[f"{name}_bb"] = beta @ bt
        # predicted MSE curve on the fine grid
        mse = ((1 - FINE)[:, None] * beta + FINE[:, None] * bt) ** 2
        rec[f"{name}_mse"] = mse.sum(1) + (1 - FINE) ** 2 * v
        # empirical: tau averaged over the R redraws, per alpha
        rec[f"{name}_tau"] = np.array([np.mean([tau(topsis(N, a * t + (1 - a) * wb).values, u)
                                                for wb in WB]) for a in ALPHAS])
        rec[f"{name}_saw"] = np.array([np.mean([tau(N.values @ (a * t + (1 - a) * wb), u)
                                                for wb in WB]) for a in ALPHAS])
        rec[f"{name}_wmse"] = np.array([np.mean(((a * t + (1 - a) * WB - wref) ** 2).sum(1))
                                         for a in ALPHAS])
    return rec


cells = [(st, sg, "per_criterion") for st in ("none", "moderate", "high")
         for sg in (0.0, 0.3, 0.6, 1.0)]
cells += [("high", 0.3, "split"), ("moderate", 0.3, "split")]
rng = np.random.default_rng(2027)
rows, curves = [], []
t0 = time.time()
for st, sg, pm in cells:
    recs = [problem(rng, st, sg, pm) for _ in range(PROBS)]
    row = {"design": pm, "redundancy": st, "sigma": sg,
           "v": np.mean([r["v"] for r in recs]), "beta2": np.mean([r["beta2"] for r in recs]),
           "vM": np.mean([r["vM"] for r in recs]), "beta2M": np.mean([r["beta2M"] for r in recs])}
    for name in ("critic", "equal"):
        mse = np.mean([r[f"{name}_mse"] for r in recs], 0)
        taus = np.mean([r[f"{name}_tau"] for r in recs], 0)
        wm = np.mean([r[f"{name}_wmse"] for r in recs], 0)
        row[f"{name}_b2"] = np.mean([r[f"{name}_b2"] for r in recs])
        row[f"{name}_bb"] = np.mean([r[f"{name}_bb"] for r in recs])
        row[f"{name}_alpha_pred"] = FINE[np.argmin(mse)]
        mseM = np.mean([r[f"{name}_mseM"] for r in recs], 0)
        ct = np.mean([r[f"{name}_ctau"] for r in recs], 0)
        row[f"{name}_alpha_predM"] = FINE[np.argmin(mseM)]
        row[f"{name}_alpha_lin"] = FINE[np.argmax(ct)]
        row[f"{name}_b2M"] = np.mean([r[f"{name}_b2M"] for r in recs])
        row[f"{name}_bbM"] = np.mean([r[f"{name}_bbM"] for r in recs])
        row[f"{name}_alpha_tau"] = ALPHAS[np.argmax(taus)]
        saw = np.mean([r[f"{name}_saw"] for r in recs], 0)
        row[f"{name}_alpha_saw"] = ALPHAS[np.argmax(saw)]
        row[f"{name}_saw_best"] = saw.max(); row[f"{name}_saw_0"] = saw[0]; row[f"{name}_saw_05"] = saw[5]
        for a, sv in zip(ALPHAS, saw):
            curves.append({"design": pm, "redundancy": st, "sigma": sg, "target": name,
                           "alpha": a, "ranker": "SAW", "tau": sv})
        row[f"{name}_tau_at_pred"] = np.interp(FINE[np.argmin(mse)], ALPHAS, taus)
        row[f"{name}_tau_best"] = taus.max()
        row[f"{name}_tau_05"] = taus[5]
        row[f"{name}_tau_0"] = taus[0]
        row[f"{name}_mse_min"] = mse.min()
        row[f"{name}_mse_05"] = np.interp(0.5, FINE, mse)
        # does lower weight error mean higher tau along the alpha path? (Spearman over grid)
        row[f"{name}_corr_wmse_tau"] = pd.Series(wm).corr(pd.Series(taus), method="spearman")
        for a, tv, mv in zip(ALPHAS, taus, wm):
            curves.append({"design": pm, "redundancy": st, "sigma": sg, "target": name,
                           "alpha": a, "ranker": "TOPSIS", "tau": tv, "weight_mse": mv})
    rows.append(row)
    print(f"{pm:13s} {st:8s} sigma={sg}: euclid a*={row['critic_alpha_pred']:.2f} M a*={row['critic_alpha_predM']:.2f} lin a*={row['critic_alpha_lin']:.2f} "
          f"SAW-best a={row['critic_alpha_saw']:.1f} TOPSIS-best a={row['critic_alpha_tau']:.1f}  ({time.time()-t0:.0f}s)", flush=True)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/S1_shrinkage_theory_check.csv", index=False)
pd.DataFrame(curves).to_csv(f"{OUT}/S1_shrinkage_curves.csv", index=False)
print(res.round(4).to_string(index=False))
