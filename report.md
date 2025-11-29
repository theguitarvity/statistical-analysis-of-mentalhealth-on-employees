# Impact of Remote Work and Organizational Support on the Mental Health of Technology Professionals

## Dataset & Design

- Source: OSMI – Mental Health in Tech Survey (Kaggle)
- Design: Between-subject (one response per participant)
- File rows: 1259
- Rows used after cleaning/filtering: 995


## Variables

- Outcome (ordinal): `work_interfere`  ∈ {Never, Rarely, Sometimes, Often}
- Factors: `remote_work` (Remote/On-site), `supervisor_support` (Supported/Not supported/Unknown), `family_history` (Yes/No), `gender` (Male/Female/Other)


## Descriptive Results

- Work interference distribution: Never: 213, Rarely: 173, Sometimes: 465, Often: 144

- Work mode distribution: On-site: 691, Remote: 304

- Supervisor support distribution: Supported: 675, Not supported: 320

Figures saved: `fig1_dist_work_interfere.png`, `fig2_remote_vs_interfere.png`, `fig3_supervisor_vs_interfere.png`.


## Associations (Chi-square)

- Remote × Work Interference: χ²(3) = 3.47, p = 0.3243; Cramér’s V = 0.059.

- Supervisor Support × Work Interference: χ²(3) = 6.01, p = 0.1111; Cramér’s V = 0.078.


## Group Comparisons (ANOVA / Kruskal–Wallis)

Kruskal–Wallis: H = 0.72, p = 0.3950, ε² = -0.000 (usado por violação de premissas).


## Modeling

**Model:** Ordinal logistic regression (proportional odds).

<details><summary>Model summary</summary>

```

OrderedModel Results ============================================================================== Dep. Variable: y Log-Likelihood: -1227.5 Model: OrderedModel AIC: 2471. Method: Maximum Likelihood BIC: 2510. Date: Sat, 29 Nov 2025 Time: 01:57:43 No. Observations: 995 Df Residuals: 987 Df Model: 5 ============================================================================== coef std err z P>|z| [0.025 0.975] ------------------------------------------------------------------------------ x1 0.2005 0.128 1.560 0.119 -0.051 0.452 x2 -0.1217 0.126 -0.966 0.334 -0.368 0.125 x3 0.9127 0.122 7.451 0.000 0.673 1.153 x4 -0.2815 0.145 -1.940 0.052 -0.566 0.003 x5 0.1762 0.399 0.441 0.659 -0.606 0.959 0/1 -1.1662 0.177 -6.595 0.000 -1.513 -0.820 1/2 -0.1083 0.071 -1.526 0.127 -0.247 0.031 2/3 0.8459 0.042 20.315 0.000 0.764 0.927 ==============================================================================

```
</details>


## Conclusions

- No statistically significant association was detected between **remote work** and **work interference** (p = 0.3243).
 No statistically significant association was detected for **supervisor support** (p = 0.1111).
 Group comparisons via **Kruskal–Wallis** suggest differences in interference across supervisor-support groups (ε² = -0.000).


**Note:** All results should be interpreted in the context of an **observational** survey; causal claims are not warranted. Potential confounders (e.g., role, company size, local culture) can be explored in extended models.
