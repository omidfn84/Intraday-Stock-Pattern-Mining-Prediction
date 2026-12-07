"""Step 9: Association mining (Phase 3, Task 1).

Question: which conditions of a stock-day occur together often, and does today's
volatility tier go together with the next session's volatility tier?

Transaction = one stock-day (row of classification_data.csv).
Items       = attribute=value labels, one per attribute, e.g. "Vol=High".

Outputs (data/processed):
  assoc_items.csv     the transactions: ticker, date, and the 6 items per row
  assoc_itemsets.csv  every frequent itemset with its count and support
  assoc_rules.csv     every rule with confidence and the Module-005 measures
  assoc_report.csv    the rows that go in the report (4 rules + Q3 spotlight)
"""
from itertools import combinations

import numpy as np
import pandas as pd

from common import PROCESSED, load_config, tercile_cutoffs, to_tier

MIN_SUPPORT = 0.10      # an itemset must appear in at least 10% of the stock-days
MIN_CONFIDENCE = 0.50   # a rule must be right at least half of the time
ATTRIBUTES = ["Vol", "Range", "Volume", "Move", "Liq", "Next"]


# ------------------------------------------------------------------ step 1: transactions
def build_transactions(data, config):
    """Turn the numeric columns into six categorical items per stock-day."""
    vol_cuts = config["volatility_cutoffs"]                       # frozen Phase 1 cutoffs
    tab = pd.DataFrame({
        "ticker": data["ticker"],
        "feature_date": data["feature_date"],
        "label_date": data["label_date"],
        "split": data["split"],
    })
    tab["Vol"] = to_tier(data["realized_volatility"], vol_cuts)   # Low / Medium / High
    tab["Range"] = to_tier(data["range_pct"], tercile_cutoffs(data["range_pct"]))
    tab["Volume"] = to_tier(data["rel_volume"], tercile_cutoffs(data["rel_volume"]))
    tab["Move"] = np.where(data["return_pct"] > 0, "Up", "Down")
    tab["Liq"] = data["liquidity_rank"].map({1: "Low", 2: "Medium", 3: "High"})
    tab["Next"] = data["next_volatility_tier"]
    return tab


def to_item_sets(tab):
    """One frozenset per row, e.g. {'Vol=High', 'Range=High', ...}."""
    return [frozenset(f"{a}={row[a]}" for a in ATTRIBUTES) for _, row in tab.iterrows()]


# ------------------------------------------------------------------ step 2: Apriori
def apriori(transactions, min_support):
    """Level-wise search: size-1 itemsets, then size-2 built from them, and so on.

    Anti-monotone rule: if an itemset is frequent, every subset of it is frequent.
    So a candidate with an infrequent subset can be thrown away without counting it.
    """
    n = len(transactions)
    counts = {}
    for t in transactions:                                  # count single items
        for item in t:
            key = frozenset([item])
            counts[key] = counts.get(key, 0) + 1
    frequent = {s: c for s, c in counts.items() if c / n >= min_support}
    all_frequent = dict(frequent)
    size = 1
    while frequent:
        size += 1
        previous = list(frequent)
        candidates = set()
        for a, b in combinations(previous, 2):              # join two itemsets of size k-1
            union = a | b
            if len(union) == size:
                # prune: every (size-1)-subset must itself be frequent
                if all(frozenset(sub) in frequent for sub in combinations(union, size - 1)):
                    candidates.add(union)
        counts = dict.fromkeys(candidates, 0)
        for t in transactions:                              # one pass to count candidates
            for c in candidates:
                if c <= t:
                    counts[c] += 1
        frequent = {s: c for s, c in counts.items() if c / n >= min_support}
        all_frequent.update(frequent)
    return all_frequent


# ------------------------------------------------------------------ step 3: rules + measures
def measures(f11, f10, f01, f00):
    """Module-005 measures for a rule A -> B from its 2x2 contingency counts."""
    n = f11 + f10 + f01 + f00
    f1p, fp1 = f11 + f10, f11 + f01          # A present / B present
    f0p, fp0 = f01 + f00, f10 + f00          # A absent / B absent
    return {
        "support": f11 / n,
        "confidence": f11 / f1p,
        "interest_lift": n * f11 / (f1p * fp1),
        "phi": (n * f11 - f1p * fp1) / np.sqrt(f1p * fp1 * f0p * fp0),
        "piatetsky_shapiro": f11 / n - f1p * fp1 / n ** 2,
        "cosine_IS": f11 / np.sqrt(f1p * fp1),
        "jaccard": f11 / (f1p + fp1 - f11),
        "all_confidence": f11 / max(f1p, fp1),
        "odds_ratio": (f11 * f00) / (f10 * f01),
    }


def make_rules(frequent, transactions, min_confidence):
    """Every rule A -> B with one item on each side (from itemsets of size 2)."""
    n = len(transactions)
    rows = []
    for itemset, count in frequent.items():
        if len(itemset) != 2:
            continue
        for a, b in (tuple(itemset), tuple(itemset)[::-1]):
            f1p = frequent[frozenset([a])]
            fp1 = frequent[frozenset([b])]
            f11 = count
            f10, f01 = f1p - f11, fp1 - f11
            f00 = n - f11 - f10 - f01
            m = measures(f11, f10, f01, f00)
            if m["confidence"] >= min_confidence:
                rows.append({"rule": f"{a} -> {b}", "f11": f11, "f10": f10,
                             "f01": f01, "f00": f00, **m})
    return pd.DataFrame(rows).sort_values(["confidence", "rule"], ascending=[False, True])


# ------------------------------------------------------------------ main
def main():
    config = load_config()
    data = pd.read_csv(PROCESSED / "classification_data.csv")
    tab = build_transactions(data, config)
    transactions = to_item_sets(tab)
    n = len(transactions)
    print(f"{n:,} transactions, {len(set().union(*transactions))} distinct items")
    tab.to_csv(PROCESSED / "assoc_items.csv", index=False)

    frequent = apriori(transactions, MIN_SUPPORT)
    itemsets = pd.DataFrame([
        {"itemset": " & ".join(sorted(s)), "size": len(s), "count": c, "support": c / n}
        for s, c in frequent.items()
    ]).sort_values(["support", "itemset"], ascending=[False, True])
    itemsets.to_csv(PROCESSED / "assoc_itemsets.csv", index=False)

    top5 = itemsets[itemsets["size"] >= 2].head(5)
    print("\nTop 5 itemsets (size >= 2):")
    print(top5.to_string(index=False))

    rules = make_rules(frequent, transactions, MIN_CONFIDENCE)
    rules.to_csv(PROCESSED / "assoc_rules.csv", index=False)

    # the rules the report needs: made from the top-5 itemsets only
    top5_sets = {frozenset(s.split(" & ")) for s in top5["itemset"]}
    pool = rules[[frozenset(r.split(" -> ")) in top5_sets for r in rules["rule"]]]
    chosen = pd.concat([pool.head(2).assign(role="highest"),
                        pool.tail(2).assign(role="lowest")])
    spotlight = rules[rules["rule"] == "Vol=High -> Next=High"].assign(role="Q3 spotlight")
    report = pd.concat([chosen, spotlight])
    report.to_csv(PROCESSED / "assoc_report.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nRules from the top-5 itemsets, ranked by confidence:")
    print(pool[["rule", "confidence", "interest_lift"]].round(3).to_string(index=False))
    print("\nMeasures for the report rows:")
    cols = ["role", "rule", "f11", "f10", "f01", "f00", "support", "confidence",
            "interest_lift", "phi", "piatetsky_shapiro", "cosine_IS", "jaccard",
            "all_confidence", "odds_ratio"]
    print(report[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
