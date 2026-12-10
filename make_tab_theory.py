"""Build LaTeX tables for the shrinkage-theory check from S1_shrinkage_theory_check.csv."""
import sys
import pandas as pd

res = pd.read_csv(sys.argv[1]); out = sys.argv[2]
lab = {"none": "None", "moderate": "Moderate", "high": "High"}

# ---- Table A: predicted vs observed best alpha (per-criterion design, CRITIC target)
A = res[res.design == "per_criterion"]
lines = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{Shrinkage theory against the simulation (heterogeneous preferences, $\rho=0.9$, $m=40$; 300 problems $\times$ 20 repeated BWM elicitations per row; CRITIC target). "
         r"$v_M$: size of the random judgment error in the ranking-relevant metric. Predicted $\alpha^*$: closed form of Eq.~\eqref{eq:alpha_star}, and the exact weighted-sum prediction from $\tfrac{2}{\pi}\arcsin c(w)$. "
         r"Observed: $\alpha$ on the grid $\{0,0.1,\ldots,1\}$ with the highest mean Kendall $\tau$ to the true ranking. Gain: mean $\tau$ at the best $\alpha$ minus mean $\tau$ of BWM alone ($\alpha=0$).}",
         r"\label{tab:theory}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llccccccc}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Predicted $\alpha^*$} & \multicolumn{2}{c}{Observed best $\alpha$} & \multicolumn{2}{c}{Gain over BWM in $\tau$}\\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Redundancy & $\sigma$ & $10^3 v_M$ & Closed form & Weighted sum & SAW & TOPSIS & SAW & TOPSIS\\", r"\midrule"]
for st in ("none", "moderate", "high"):
    for _, r in A[A.redundancy == st].iterrows():
        lines.append(f"{lab[st]} & {r.sigma:.1f} & {1000*r.vM:.2f} & {r.critic_alpha_predM:.2f} & {r.critic_alpha_lin:.2f} & "
                     f"{r.critic_alpha_saw:.1f} & {r.critic_alpha_tau:.1f} & "
                     f"{r.critic_saw_best-r.critic_saw_0:+.4f} & {r.critic_tau_best-r.critic_tau_0:+.4f}\\\\")
    if st != "high":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}"]
open(f"{out}/tab_theory.tex", "w").write("\n".join(lines) + "\n")

# ---- Table B: bias cancellation (P3), sigma = 0.3, moderate/high, both designs
B = res[(res.sigma == 0.3) & (res.redundancy.isin(["moderate", "high"]))]
lines = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Bias cancellation (prediction P3; $\sigma=0.3$, 300 problems per row). $\|\beta+b\|_M^2$ is the bias term of Eq.~\eqref{eq:shrink_half} ($\times10^3$) for the CRITIC and equal-weight targets; "
         r"$\Delta\tau$ is the observed accuracy of the CRITIC blend minus the equal-weight blend at $\alpha=0.5$.}",
         r"\label{tab:cancel}",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llcccc}", r"\toprule",
         r" & & \multicolumn{2}{c}{$10^3\|\beta+b\|_M^2$} & \multicolumn{2}{c}{$\Delta\tau$ (CRITIC $-$ Equal)}\\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"Design & Redundancy & CRITIC & Equal & SAW & TOPSIS\\", r"\midrule"]
for pm, pl in (("per_criterion", "Per criterion"), ("split", "Split")):
    for st in ("moderate", "high"):
        r = B[(B.design == pm) & (B.redundancy == st)].iloc[0]
        bc = r.beta2M + 2 * r.critic_bbM + r.critic_b2M
        be = r.beta2M + 2 * r.equal_bbM + r.equal_b2M
        lines.append(f"{pl} & {lab[st]} & {1000*bc:.2f} & {1000*be:.2f} & "
                     f"{r.critic_saw_05-r.equal_saw_05:+.4f} & {r.critic_tau_05-r.equal_tau_05:+.4f}\\\\")
lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
open(f"{out}/tab_cancel.tex", "w").write("\n".join(lines) + "\n")

# summary for the text
cols = ["design", "redundancy", "sigma", "vM", "critic_alpha_predM", "critic_alpha_lin", "critic_alpha_saw",
        "critic_alpha_tau", "critic_saw_0", "critic_saw_best", "critic_saw_05", "critic_tau_0", "critic_tau_best",
        "critic_tau_05", "equal_alpha_saw", "equal_alpha_tau", "equal_saw_best", "equal_saw_0", "equal_tau_best",
        "equal_tau_0", "equal_saw_05", "equal_tau_05", "critic_alpha_pred"]
print(res[cols].round(4).to_string(index=False))
