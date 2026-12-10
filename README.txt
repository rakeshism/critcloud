New experiment for the FGCS version (Section 4.3, Section 5.5, Tables 11-12).
Run from outside the critcloud repo folder:
  python -I exp_shrinkage_theory.py <path-to-critcloud-repo> results
  python make_tab_theory.py results/S1_shrinkage_theory_check.csv <tables-folder>
Settings used: PROBS=300, R=20 (defaults are R=20, PROBS=200, so set PROBS=300), seed 2027.
Run with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5. Takes about 20 minutes.
Add both scripts and the two CSV files to the GitHub repository and the Zenodo release before submission.

Figures: make_figs.py redraws all 11 colour figures of the paper from the repo results folder
and the two new CSV files:
  python make_figs.py <repo>/results <new-results-folder> <figures-folder>
