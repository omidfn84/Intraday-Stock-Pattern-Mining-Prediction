"""Step 9b: figures for the association analysis (Task 1).

  figures/fig10_top_itemsets.png      the 5 most frequent itemsets (bar chart)
  figures/fig11_rules_scatter.png     every rule: support vs confidence, coloured by lift
"""
import matplotlib
matplotlib.use("Agg")                          # save files without opening windows
import matplotlib.pyplot as plt
import pandas as pd

from common import FIGURES, PROCESSED


def main():
    FIGURES.mkdir(exist_ok=True)
    itemsets = pd.read_csv(PROCESSED / "assoc_itemsets.csv")
    rules = pd.read_csv(PROCESSED / "assoc_rules.csv")
    report = pd.read_csv(PROCESSED / "assoc_report.csv")

    # ---- Figure 10: top-5 itemsets of size >= 2 ----
    top5 = itemsets[itemsets["size"] >= 2].head(5).iloc[::-1]       # reversed: biggest on top
    colors = ["#e07b00" if s == "Next=High & Vol=High" else "#2f6fbd" for s in top5["itemset"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.barh(top5["itemset"], top5["support"], color=colors)
    for y, (sup, cnt) in enumerate(zip(top5["support"], top5["count"])):
        ax.text(sup + 0.003, y, f"{sup:.3f}  ({cnt} days)", va="center", fontsize=9)
    ax.set_xlim(0, 0.34)
    ax.set_xlabel("Support (share of the 2,596 stock-days)")
    ax.set_title("Five most frequent itemsets (size 2)")
    ax.text(0.0, -0.22, "orange bar = volatility today and tomorrow (Q3)", transform=ax.transAxes,
            ha="left", fontsize=8, color="#e07b00")
    fig.savefig(FIGURES / "fig10_top_itemsets.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 11: all rules, support vs confidence, coloured by lift ----
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    sc = ax.scatter(rules["support"], rules["confidence"], c=rules["interest_lift"],
                    cmap="viridis", s=45, edgecolor="none")
    fig.colorbar(sc, ax=ax, label="Lift (Interest)")
    marks = {"highest": "^", "lowest": "v", "Q3 spotlight": "*"}
    for role, marker in marks.items():                      # circle the rules used in the report
        sub = report[report["role"] == role]
        ax.scatter(sub["support"], sub["confidence"], s=170 if role != "Q3 spotlight" else 260,
                   facecolor="none", edgecolor="red", marker="o", linewidth=1.6)
    offsets = {"Range=High -> Vol=High": (-140, -4), "Vol=Low -> Range=Low": (-150, 8),
               "Vol=High -> Next=High": (-150, -60), "Range=High -> Next=High": (-150, -4),
               "Next=High -> Range=High": (10, -14)}            # label positions, in points
    for _, r in report.iterrows():
        ax.annotate(f"{r['rule']} ({r['role']})", (r["support"], r["confidence"]),
                    textcoords="offset points", xytext=offsets[r["rule"]], fontsize=7,
                    arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.7})
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.set_title(f"All {len(rules)} rules (support >= 0.10, confidence >= 0.50)")
    ax.set_xlim(0.14, 0.27)
    ax.set_ylim(0.49, 0.80)
    fig.savefig(FIGURES / "fig11_rules_scatter.png", dpi=200, bbox_inches="tight")
    print("Saved figures 10 and 11 to", FIGURES)


if __name__ == "__main__":
    main()
