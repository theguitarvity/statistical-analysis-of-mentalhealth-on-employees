import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (9, 5)

ORDER_WORK = ["Never", "Rarely", "Sometimes", "Often"]

def generate_plots(df: pd.DataFrame) -> None:
    """
    Gera 5 figuras PNG:
      fig1_dist_work_interfere.png
      fig2_remote_vs_interfere.png
      fig3_supervisor_vs_interfere.png
      fig4_family_vs_interfere.png
      fig5_high_interference_by_family.png
    """
    # Garantir ordem correta do outcome
    df = df.copy()
    df["work_interfere"] = pd.Categorical(
        df["work_interfere"],
        categories=ORDER_WORK,
        ordered=True
    )

    # ----------------------------------------------------
    # Plot 1: Distribuição de Work Interference
    # ----------------------------------------------------
    plt.figure()
    ax = sns.countplot(
        x="work_interfere",
        data=df,
        order=ORDER_WORK
    )
    ax.set_title("Distribution of Work Interference")
    ax.set_xlabel("Work Interference (Never → Often)")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig("fig1_dist_work_interfere.png", dpi=160)
    plt.close()

    # ----------------------------------------------------
    # Plot 2: Remote Work vs Work Interference (barras empilhadas)
    # ----------------------------------------------------
    plt.figure()
    ct_remote = pd.crosstab(df["remote_work"], df["work_interfere"],
                            normalize="index")
    ct_remote = ct_remote[ORDER_WORK]  # garantir ordem
    ct_remote.plot(kind="bar", stacked=True, ax=plt.gca())
    plt.title("Remote Work vs Work Interference (Row-normalized)")
    plt.xlabel("Work Mode")
    plt.ylabel("Proportion")
    plt.legend(title="Work Interference", bbox_to_anchor=(1.02, 1),
               loc="upper left")
    plt.tight_layout()
    plt.savefig("fig2_remote_vs_interfere.png", dpi=160)
    plt.close()

    # ----------------------------------------------------
    # Plot 3: Supervisor Support vs Work Interference (barras empilhadas)
    # ----------------------------------------------------
    plt.figure()
    ct_sup = pd.crosstab(df["supervisor_support"], df["work_interfere"],
                         normalize="index")
    # Se tiver "Unknown", ele entra como mais uma barra
    cols = [c for c in ORDER_WORK if c in ct_sup.columns]
    ct_sup = ct_sup[cols]
    ct_sup.plot(kind="bar", stacked=True, ax=plt.gca())
    plt.title("Supervisor Support vs Work Interference (Row-normalized)")
    plt.xlabel("Supervisor/Org Support")
    plt.ylabel("Proportion")
    plt.legend(title="Work Interference", bbox_to_anchor=(1.02, 1),
               loc="upper left")
    plt.tight_layout()
    plt.savefig("fig3_supervisor_vs_interfere.png", dpi=160)
    plt.close()

    # ----------------------------------------------------
    # Plot 4: Family History vs Work Interference (barras empilhadas)
    # ----------------------------------------------------
    plt.figure()
    ct_fam = pd.crosstab(df["family_history"], df["work_interfere"],
                         normalize="index")
    ct_fam = ct_fam[ORDER_WORK]
    ct_fam.plot(kind="bar", stacked=True, ax=plt.gca())
    plt.title("Family History vs Work Interference (Row-normalized)")
    plt.xlabel("Family History of Mental Illness")
    plt.ylabel("Proportion")
    plt.legend(title="Work Interference", bbox_to_anchor=(1.02, 1),
               loc="upper left")
    plt.tight_layout()
    plt.savefig("fig4_family_vs_interfere.png", dpi=160)
    plt.close()

    # ----------------------------------------------------
    # Plot 5: Proportion of High Interference by Family History
    # (high_interference = 1 se Sometimes/Often)
    # ----------------------------------------------------
    if "high_interference" not in df.columns:
        df["high_interference"] = df["work_interfere"].isin(
            ["Sometimes", "Often"]
        ).astype(int)

    plt.figure()
    prop_high = df.groupby("family_history")["high_interference"].mean()
    prop_high.plot(kind="bar", ax=plt.gca())
    plt.title("High Work Interference by Family History")
    plt.xlabel("Family History of Mental Illness")
    plt.ylabel("Proportion with High Interference")
    plt.tight_layout()
    plt.savefig("fig5_high_interference_by_family.png", dpi=160)
    plt.close()

    print("✅ Figures generated: fig1–fig5")


# ------------------------------------------------------------------
# Chamada no final do teu script, depois de terminar limpeza/analises
# ------------------------------------------------------------------
if __name__ == "__main__":
    # ... todo o resto do analysis.py ...
    generate_plots(df)
