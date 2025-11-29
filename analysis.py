#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analysis script for:
Title: Impact of Remote Work and Organizational Support on the Mental Health of Technology Professionals
Dataset: 'Mental Health in Tech Survey' (OSMI, Kaggle)
File expected: ./survey.csv

Outputs:
- Figures:
    fig1_dist_work_interfere.png
    fig2_remote_vs_interfere.png
    fig3_supervisor_vs_interfere.png
- Markdown report:
    report.md
"""

import os
import math
import textwrap
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel


# ----------------------------
# 0) Helpers
# ----------------------------

def stdcol(s):
    """Standardize raw survey strings into canonical categories."""
    if pd.isna(s):
        return np.nan
    return str(s).strip()

def map_yes_no(val):
    """Map various yes/no variants to {Yes, No, Other}."""
    if pd.isna(val):
        return np.nan
    v = str(val).strip().lower()
    if v in {"yes", "y", "true", "1"}:
        return "Yes"
    if v in {"no", "n", "false", "0"}:
        return "No"
    return "Other"

def map_remote(val):
    if pd.isna(val):
        return np.nan
    v = str(val).strip().lower()
    if v in {"yes", "y", "true", "1", "sometimes"}:
        # alguns anos têm "Sometimes" -> tratamos como "Some/Full Remote"
        return "Remote"
    if v in {"no", "n", "false", "0"}:
        return "On-site"
    return "Remote" if "remot" in v else "On-site"

def map_supervisor_support(val):
    # Em OSMI, a coluna costuma chamar-se 'supervisor' (Are you willing to discuss with your supervisor?)
    # ou algo similar; mapeamos respostas positivas para "Supported".
    if pd.isna(val):
        return np.nan
    v = str(val).strip().lower()
    positives = {"yes", "some of them", "open", "very open"}
    negatives = {"no", "not sure", "no one", "none"}
    if v in positives:
        return "Supported"
    if v in negatives:
        return "Not supported"
    # Heurística para textos livres
    if "yes" in v or "open" in v or "support" in v:
        return "Supported"
    if "no" in v or "not" in v or "none" in v:
        return "Not supported"
    return "Unknown"

def map_work_interfere(val):
    # Ordinal canonical
    if pd.isna(val):
        return np.nan
    v = str(val).strip().lower()
    if v.startswith("never"):
        return "Never"
    if v.startswith("rare"):
        return "Rarely"
    if v.startswith("some"):
        return "Sometimes"
    if v.startswith("often") or v.startswith("freq"):
        return "Often"
    return np.nan

ORDER_WORK = ["Never", "Rarely", "Sometimes", "Often"]
ORDER_WORK_MAP = {k: i for i, k in enumerate(ORDER_WORK)}  # Never=0 ... Often=3

def cramers_v(conf_mat):
    chi2 = stats.chi2_contingency(conf_mat, correction=False)[0]
    n = conf_mat.sum().sum()
    r, k = conf_mat.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))

def eta_squared_anova(ss_between, ss_total):
    return ss_between / ss_total if ss_total > 0 else np.nan

def epsilon_squared_kruskal(H, k, n):
    # Epsilon-squared effect size for Kruskal-Wallis
    return (H - (k - 1)) / (n - 1) if (n - 1) > 0 else np.nan


# ----------------------------
# 1) Load & basic cleaning
# ----------------------------

CSV_PATH = "./survey.csv"
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError("survey.csv não encontrado na pasta atual.")

df_raw = pd.read_csv(CSV_PATH)
df = df_raw.copy()
df.columns = [c.strip().lower() for c in df.columns]

# Colunas candidatas (nomes variam entre edições do OSMI)
candidates = {
    "age": ["age"],
    "gender": ["gender", "sex"],
    "country": ["country"],
    "remote_work": ["remote_work", "remote work"],
    "family_history": ["family_history", "family history of mental illness", "family history"],
    "work_interfere": ["work_interfere", "work interfere"],
    "supervisor": ["supervisor", "willing to discuss with supervisor", "supervisor_support"],
    "benefits": ["benefits", "mental health benefits"],
}

def pick(colnames):
    for c in colnames:
        if c in df.columns:
            return c
    return None

col_age = pick(candidates["age"])
col_gender = pick(candidates["gender"])
col_country = pick(candidates["country"])
col_remote = pick(candidates["remote_work"])
col_family = pick(candidates["family_history"])
col_interf = pick(candidates["work_interfere"])
col_superv = pick(candidates["supervisor"])
col_benef = pick(candidates["benefits"])

needed = [col_interf, col_remote, col_superv, col_family, col_gender]
if any(c is None for c in needed):
    missing = [k for k, v in zip(
        ["work_interfere", "remote_work", "supervisor", "family_history", "gender"], needed
    ) if v is None]
    raise ValueError(f"As seguintes variáveis não foram encontradas no CSV: {missing}. "
                     "Abra o arquivo e ajuste os mapeamentos no script.")

# Seleção básica e padronização
keep_cols = [c for c in [col_age, col_gender, col_country, col_remote, col_family, col_interf, col_superv, col_benef] if c]
df = df[keep_cols].copy()

df["work_interfere"] = df[col_interf].map(map_work_interfere)
df["remote_work"] = df[col_remote].map(map_remote)
df["family_history"] = df[col_family].map(map_yes_no)
df["gender_std"] = df[col_gender].apply(stdcol)
df["supervisor_support"] = df[col_superv].map(map_supervisor_support)

if col_age:
    df["age"] = pd.to_numeric(df[col_age], errors="coerce")

# Remover linhas sem outcome ou sem fatores essenciais
df = df.dropna(subset=["work_interfere", "remote_work", "supervisor_support", "family_history"])

# Ordenar outcome como categoria ordinal
df["work_interfere"] = pd.Categorical(df["work_interfere"], categories=ORDER_WORK, ordered=True)

# Codificar como 0..3 de forma NUMÉRICA (Never=0, Rarely=1, Sometimes=2, Often=3)
df["work_interfere_num"] = df["work_interfere"].cat.codes.astype(float)
# Onde a categoria é NaN, mantém NaN
df.loc[df["work_interfere"].isna(), "work_interfere_num"] = np.nan

# Binário para modelagem alternativa
df["high_interference"] = df["work_interfere"].isin(["Sometimes", "Often"]).astype(int)


# ----------------------------
# 2) Descriptive stats & plots
# ----------------------------

sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (9, 5)

# Distribuição do outcome
ax = sns.countplot(x="work_interfere", data=df, order=ORDER_WORK)
ax.set_title("Distribution of Work Interference")
ax.set_xlabel("Work Interference (Never → Often)")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig("fig1_dist_work_interfere.png", dpi=160)
plt.close()

# Remote vs outcome (stacked bars)
ct_remote = pd.crosstab(df["remote_work"], df["work_interfere"], normalize="index")
ct_remote.loc[:, ORDER_WORK].plot(kind="bar", stacked=True)
plt.title("Remote Work vs Work Interference (Row-normalized)")
plt.xlabel("Work Mode")
plt.ylabel("Proportion")
plt.legend(title="Work Interference", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("fig2_remote_vs_interfere.png", dpi=160)
plt.close()

# Supervisor support vs outcome
ct_sup = pd.crosstab(df["supervisor_support"], df["work_interfere"], normalize="index")
ct_sup.loc[:, ORDER_WORK].plot(kind="bar", stacked=True)
plt.title("Supervisor Support vs Work Interference (Row-normalized)")
plt.xlabel("Supervisor/Org Support")
plt.ylabel("Proportion")
plt.legend(title="Work Interference", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("fig3_supervisor_vs_interfere.png", dpi=160)
plt.close()


# ----------------------------
# 3) Association tests (Chi-square)
# ----------------------------

# remote_work x work_interfere
tbl_remote = pd.crosstab(df["remote_work"], df["work_interfere"])
chi2_r, p_r, dof_r, exp_r = stats.chi2_contingency(tbl_remote)
cv_remote = cramers_v(tbl_remote)

# supervisor_support x work_interfere
tbl_sup = pd.crosstab(df["supervisor_support"], df["work_interfere"])
chi2_s, p_s, dof_s, exp_s = stats.chi2_contingency(tbl_sup)
cv_sup = cramers_v(tbl_sup)


# ----------------------------
# 4) ANOVA vs Kruskal (work_interfere_num ~ supervisor_support)
# ----------------------------

# Premissas: normalidade dos resíduos e homogeneidade de variâncias entre grupos
anova_text = ""
effsize_anova = np.nan
effsize_kw = np.nan

df["work_interfere_num"] = pd.to_numeric(df["work_interfere_num"], errors="coerce")
# Prepara dados
df_anova = df[["work_interfere_num", "supervisor_support"]].dropna()
# OLS com codificação categórica
model = smf.ols("work_interfere_num ~ C(supervisor_support)", data=df_anova).fit()
resid = model.resid

# Shapiro-Wilk nos resíduos (para amostras grandes, pode rejeitar facilmente; usar apenas como guia)
shapiro_p = stats.shapiro(resid.sample(n=min(5000, len(resid)), random_state=42))[1] if len(resid) >= 3 else 1.0

# Levene para homogeneidade
groups = [g["work_interfere_num"].values for _, g in df_anova.groupby("supervisor_support")]
levene_p = stats.levene(*groups, center="median")[1] if len(groups) >= 2 else 1.0

if shapiro_p > 0.05 and levene_p > 0.05:
    # ANOVA
    anova_table = sm.stats.anova_lm(model, typ=2)
    ss_between = float(anova_table.loc["C(supervisor_support)", "sum_sq"])
    ss_total = ss_between + float(anova_table.loc["Residual", "sum_sq"])
    effsize_anova = eta_squared_anova(ss_between, ss_total)
    f_val = float(anova_table.loc["C(supervisor_support)", "F"])
    p_val = float(anova_table.loc["C(supervisor_support)", "PR(>F)"])
    anova_text = f"ANOVA: F = {f_val:.2f}, p = {p_val:.4f}, η² = {effsize_anova:.3f} (premissas atendidas)."
else:
    # Kruskal–Wallis
    kw_stat, kw_p = stats.kruskal(*groups)
    # epsilon² como tamanho de efeito
    k = len(groups)
    n = sum(len(g) for g in groups)
    effsize_kw = epsilon_squared_kruskal(kw_stat, k, n)
    anova_text = f"Kruskal–Wallis: H = {kw_stat:.2f}, p = {kw_p:.4f}, ε² = {effsize_kw:.3f} (usado por violação de premissas)."


# ----------------------------
# 5) Ordinal (fallback: binary) regression
# ----------------------------

# Prepara preditores
df_mod = df[[
    "work_interfere",
    "work_interfere_num",
    "high_interference",
    "remote_work",
    "supervisor_support",
    "family_history",
    "gender_std"
]].dropna().copy()

# Codificações simples
df_mod["remote_work_bin"] = (df_mod["remote_work"] == "Remote").astype(int)
df_mod["support_bin"] = (df_mod["supervisor_support"] == "Supported").astype(int)
df_mod["family_bin"] = (df_mod["family_history"] == "Yes").astype(int)

# Colapsa gênero em 3 categorias
def map_gender(g):
    if pd.isna(g):
        return "Other"
    v = str(g).lower()
    if "female" in v or v in {"f", "woman", "fem"}:
        return "Female"
    if "male" in v or v in {"m", "man"}:
        return "Male"
    return "Other"

df_mod["gender3"] = df_mod["gender_std"].map(map_gender)

# Design matrix X (preditores) com dummies
X = pd.get_dummies(
    df_mod[["remote_work_bin", "support_bin", "family_bin", "gender3"]],
    drop_first=True
)

# Garante que tudo é numérico
X = X.apply(pd.to_numeric, errors="coerce")

# Outcome para modelo ordinal (0..3)
y_ord = df_mod["work_interfere"].cat.codes.astype(int)

# Outcome binário (alta interferência)
y_bin = df_mod["high_interference"].astype(int)

# Remove linhas com NaN em X
mask = ~X.isna().any(axis=1)
X = X.loc[mask]
y_ord = y_ord.loc[mask]
y_bin = y_bin.loc[mask]

# Converte para arrays numéricos (evita dtype=object)
X_np = np.asarray(X, dtype=float)
y_ord_np = np.asarray(y_ord, dtype=int)
y_bin_np = np.asarray(y_bin, dtype=int)

ord_result_summary = "N/A"
logit_result_summary = "N/A"
used_model = "ordinal"

try:
    # Modelo de regressão logística ordinal (proportional odds)
    ord_model = OrderedModel(y_ord_np, X_np, distr="logit")
    ord_fit = ord_model.fit(method="bfgs", disp=False, maxiter=200)
    ord_result_summary = ord_fit.summary().as_text()
except Exception as e:
    # Fallback: regressão logística binária (alta vs baixa interferência)
    used_model = "binary"
    Xb = sm.add_constant(X_np, has_constant="add")
    logit = sm.Logit(y_bin_np, Xb, missing="drop").fit(disp=False, maxiter=200)
    logit_result_summary = logit.summary().as_text()



# ----------------------------
# 6) Generate Markdown report
# ----------------------------

n_total = len(df_raw)
n_used = len(df)
levels_remote = df["remote_work"].value_counts().to_dict()
levels_sup = df["supervisor_support"].value_counts().to_dict()
levels_work = df["work_interfere"].value_counts().loc[ORDER_WORK].dropna().astype(int).to_dict()

def fmt_dict(d):
    return ", ".join([f"{k}: {v}" for k, v in d.items()])

p_sig = lambda p: ("**" if p < 0.01 else "*" if p < 0.05 else "")

md = []

md.append("# Impact of Remote Work and Organizational Support on the Mental Health of Technology Professionals\n")
md.append("## Dataset & Design\n")
md.append(f"- Source: OSMI – Mental Health in Tech Survey (Kaggle)\n"
          f"- Design: Between-subject (one response per participant)\n"
          f"- File rows: {n_total}\n"
          f"- Rows used after cleaning/filtering: {n_used}\n")
md.append("\n## Variables\n")
md.append("- Outcome (ordinal): `work_interfere`  ∈ {Never, Rarely, Sometimes, Often}\n"
          "- Factors: `remote_work` (Remote/On-site), `supervisor_support` (Supported/Not supported/Unknown), `family_history` (Yes/No), `gender` (Male/Female/Other)\n")

md.append("\n## Descriptive Results\n")
md.append(f"- Work interference distribution: {fmt_dict(levels_work)}\n")
md.append(f"- Work mode distribution: {fmt_dict(levels_remote)}\n")
md.append(f"- Supervisor support distribution: {fmt_dict(levels_sup)}\n")
md.append("Figures saved: `fig1_dist_work_interfere.png`, `fig2_remote_vs_interfere.png`, `fig3_supervisor_vs_interfere.png`.\n")

md.append("\n## Associations (Chi-square)\n")
md.append(f"- Remote × Work Interference: χ²({dof_r}) = {chi2_r:.2f}, p = {p_r:.4f}{p_sig(p_r)}; Cramér’s V = {cv_remote:.3f}.\n")
md.append(f"- Supervisor Support × Work Interference: χ²({dof_s}) = {chi2_s:.2f}, p = {p_s:.4f}{p_sig(p_s)}; Cramér’s V = {cv_sup:.3f}.\n")

md.append("\n## Group Comparisons (ANOVA / Kruskal–Wallis)\n")
md.append(f"{anova_text}\n")

md.append("\n## Modeling\n")
if used_model == "ordinal":
    md.append("**Model:** Ordinal logistic regression (proportional odds).\n\n<details><summary>Model summary</summary>\n\n```\n")
    md.append(textwrap.shorten(ord_result_summary, width=6000, placeholder="\n... (truncated) ..."))
    md.append("\n```\n</details>\n")
else:
    md.append("**Model:** Binary logistic regression (high vs low interference, fallback).\n\n<details><summary>Model summary</summary>\n\n```\n")
    md.append(textwrap.shorten(logit_result_summary, width=6000, placeholder="\n... (truncated) ..."))
    md.append("\n```\n</details>\n")

# Simple interpretation block
md.append("\n## Conclusions\n")
# Remote
if p_r < 0.05:
    md.append(f"- There is a **statistically significant** association between **remote work** and **work interference** (p = {p_r:.4f}), "
              f"with an effect size of Cramér’s V = {cv_remote:.3f}.")
else:
    md.append(f"- No statistically significant association was detected between **remote work** and **work interference** (p = {p_r:.4f}).")
# Supervisor
if p_s < 0.05:
    md.append(f" There is also a **significant** association for **supervisor support** (p = {p_s:.4f}), "
              f"Cramér’s V = {cv_sup:.3f}.")
else:
    md.append(f" No statistically significant association was detected for **supervisor support** (p = {p_s:.4f}).")

# ANOVA/KW
if "ANOVA:" in anova_text:
    md.append(" Group comparisons via **ANOVA** indicate differences in mean interference across supervisor-support groups "
              f"(η² = {effsize_anova:.3f}).")
else:
    md.append(" Group comparisons via **Kruskal–Wallis** suggest differences in interference across supervisor-support groups "
              f"(ε² = {effsize_kw:.3f}).")

md.append("\n\n**Note:** All results should be interpreted in the context of an **observational** survey; causal claims are not warranted. "
          "Potential confounders (e.g., role, company size, local culture) can be explored in extended models.\n")

with open("report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md))

print("✅ Done. Generated figures and report.md")
