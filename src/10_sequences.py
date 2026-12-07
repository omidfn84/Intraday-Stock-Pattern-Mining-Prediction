"""Step 10: Stage-volume and intraday-direction sequence mining (Phase 3).

The stage-volume analysis is the required sequential core.  The direction
analysis is kept as a separately labeled Q4 extension.
"""
from itertools import product

import numpy as np
import pandas as pd

from common import (PROCESSED, STAGE_LABELS, load_config, save_config,
                    tercile_cutoffs, to_tier)

STAGES = STAGE_LABELS


def build_stage_sequences(bars, config):
    """Build one five-stage volume sequence per eligible ticker-day."""
    calib = set(config["calibration_days"])
    discovery_start = config["main_start"]
    discovery_end = config["main_end"]

    calibration = bars[bars["session_date"].isin(calib)].copy()
    calibration = calibration.sort_values(["ticker", "bar_start_utc"])
    stage_counts = calibration.groupby(["ticker", "session_stage"]).size()

    baselines = (
        calibration.groupby(["ticker", "session_stage"])["volume"]
        .mean()
        .rename("baseline_volume")
        .reset_index()
    )

    study = bars[
        bars["session_date"].between(discovery_start, discovery_end)
    ].copy()
    study = study.sort_values(["ticker", "session_date", "bar_start_utc"])

    observed = (
        study.groupby(["ticker", "session_date", "session_stage"])["volume"]
        .agg(mean_volume="mean", bar_count="size")
        .reset_index()
    )
    full_stage = (
        pd.MultiIndex.from_tuples(
            [(s, d, stage) for s, d in observed[["ticker", "session_date"]].drop_duplicates().itertuples(index=False, name=None)
             for stage in STAGES],
            names=["ticker", "session_date", "session_stage"],
        )
    )
    observed = observed.set_index(["ticker", "session_date", "session_stage"]).reindex(full_stage).reset_index()
    observed = observed.merge(baselines, on=["ticker", "session_stage"], how="left")
    observed["ratio"] = observed["mean_volume"] / observed["baseline_volume"]

    stage_bar_expectations = {"Opening": 6, "Morning": 18, "Midday": 24,
                              "Afternoon": 24, "Closing": 6}
    observed["stage_pass"] = observed.apply(
        lambda r: pd.notna(r["bar_count"])
        and r["bar_count"] >= int(np.ceil(0.95 * stage_bar_expectations[r["session_stage"]])),
        axis=1,
    )
    pass_by_day = observed.groupby(["ticker", "session_date"])["stage_pass"].all()
    pass_by_day = pass_by_day[pass_by_day]
    observed = observed.set_index(["ticker", "session_date"]).loc[
        pd.MultiIndex.from_tuples(pass_by_day.index, names=["ticker", "session_date"])
    ].reset_index()

    # Stage-specific cutoffs are frozen from the discovery ratios through Oct 23.
    cutoffs = {}
    for stage in STAGES:
        values = observed.loc[
            observed["session_stage"].eq(stage),
            "ratio",
        ].dropna()
        cutoffs[stage] = tercile_cutoffs(values)

    observed["level"] = observed.apply(
        lambda r: to_tier(pd.Series([r["ratio"]]), cutoffs[r["session_stage"]]).iloc[0],
        axis=1,
    )

    pivot = observed.pivot(index=["ticker", "session_date"], columns="session_stage",
                           values="level").reindex(columns=STAGES)
    pivot = pivot.dropna()
    pivot.columns.name = None
    data = pivot.reset_index()
    data["sequence"] = data[STAGES].agg(",".join, axis=1)
    data = data[["ticker", "session_date"] + STAGES + ["sequence"]]

    cutoff_rows = [
        {"stage": stage, "low_medium_cutoff": cutoffs[stage][0],
         "medium_high_cutoff": cutoffs[stage][1]}
        for stage in STAGES
    ]
    return data, pd.DataFrame(cutoff_rows)


def ordered_subsequence_count(sequences, pattern):
    """Count sequences containing pattern in order; gaps are allowed."""
    count = 0
    target = list(pattern)
    for sequence in sequences:
        position = 0
        for symbol in sequence:
            if position < len(target) and symbol == target[position]:
                position += 1
                if position == len(target):
                    break
        if position == len(target):
            count += 1
    return count


def build_stage_patterns(sequences):
    """Enumerate all observed symbols and return context plus length 3-5 patterns."""
    n = len(sequences)
    rows = []
    for length in range(1, 6):
        for pattern in product(["Low", "Medium", "High"], repeat=length):
            count = ordered_subsequence_count(sequences, pattern)
            if count:
                rows.append({"length": length, "pattern": ",".join(pattern),
                             "count": count, "support": count / n,
                             "min_support_0_10": count / n >= 0.10})
    return pd.DataFrame(rows).sort_values(
        ["length", "support", "pattern"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def build_stage_rules(patterns, sequences):
    """Build prefix -> final-level rules from the top length 3-5 patterns."""
    eligible = patterns[patterns["length"].between(3, 5)].copy()
    top_two = eligible.sort_values(
        ["support", "length", "pattern"],
        ascending=[False, True, True],
    ).head(2)
    rows = []
    n = len(sequences)
    for rank, (_, row) in enumerate(top_two.iterrows(), start=1):
        symbols = row["pattern"].split(",")
        antecedent = symbols[:-1]
        consequent = symbols[-1]
        prefix_count = ordered_subsequence_count(sequences, antecedent)
        confidence = row["count"] / prefix_count if prefix_count else 0.0
        rows.append({
            "rank": rank,
            "antecedent": ",".join(antecedent),
            "consequent": consequent,
            "rule": f"[{','.join(antecedent)}] -> [{consequent}]",
            "pattern": row["pattern"],
            "pattern_count": row["count"],
            "prefix_count": prefix_count,
            "support": row["support"],
            "confidence": confidence,
        })
    return pd.DataFrame(rows)


def add_direction_columns(sequences):
    """Not used by stage data; placeholder for a common sequence result shape."""
    return sequences


def build_direction_windows(bars, config):
    """Build fixed 30-minute, 3-antecedent + 3-future direction patterns."""
    discovery_end = config["main_end"]
    discovery = bars[bars["session_date"] <= discovery_end].copy()
    discovery = discovery.sort_values(["ticker", "bar_start_utc"])

    flat_5min = discovery.copy()
    flat_5min["absolute_return"] = (flat_5min["close"] / flat_5min["open"] - 1).abs()
    # The 20th percentile is computed on discovery bars through the locked end date.
    flat_5 = float(flat_5min["absolute_return"].quantile(0.20))

    rows = []
    for (ticker, day), group in discovery.groupby(["ticker", "session_date"], sort=True):
        group = group.sort_values("bar_start_utc").reset_index(drop=True)
        if len(group) < 78:
            continue
        times = group["bar_start_utc"].dt.tz_convert("America/New_York")
        if times.duplicated().any():
            continue
        expected_times = pd.date_range(
            str(day) + " 09:30", str(day) + " 16:00",
            freq="5min", tz="America/New_York",
        )[:-1]
        if len(expected_times) != len(group) or not np.all(
            times.to_numpy() == expected_times.to_numpy()
        ):
            continue
        for start in range(0, len(group) - 5, 6):
            block = group.iloc[start:start + 6]
            if len(block) != 6:
                continue
            input_returns = block.iloc[:3]["close"] / block.iloc[:3]["open"] - 1
            antecedent = np.where(input_returns < -flat_5, "Down",
                                  np.where(input_returns > flat_5, "Up", "Flat")).tolist()
            future_open = block.iloc[3]["open"]
            future_close = block.iloc[5]["close"]
            future_return = future_close / future_open - 1
            rows.append({
                "ticker": ticker,
                "session_date": day,
                "block_start": block.iloc[0]["bar_start_utc"],
                "input_1": antecedent[0],
                "input_2": antecedent[1],
                "input_3": antecedent[2],
                "future_5min_return": future_return,
            })

    windows = pd.DataFrame(rows)
    if windows.empty:
        return windows, flat_5, None

    flat_15 = float(windows["future_5min_return"].abs().quantile(0.20))
    windows["outcome"] = np.where(windows["future_5min_return"] < -flat_15, "Down",
                                  np.where(windows["future_5min_return"] > flat_15, "Up", "Flat"))
    windows["pattern"] = (windows["input_1"] + "," + windows["input_2"] + "," +
                          windows["input_3"] + "," + windows["outcome"])
    thresholds = {"five_minute_flat_threshold": flat_5,
                  "next_15_minute_flat_threshold": flat_15}
    return windows, flat_5, thresholds


def build_direction_patterns(windows):
    """Enumerate the complete 81 four-symbol fixed-length direction patterns."""
    if windows is None or windows.empty:
        return pd.DataFrame(columns=["pattern", "count", "support"])
    n = len(windows)
    counts = {}
    for antecedent in product(["Down", "Flat", "Up"], repeat=3):
        prefix = ",".join(antecedent)
        for outcome in ["Down", "Flat", "Up"]:
            pattern = prefix + "," + outcome
            counts[pattern] = int((windows["pattern"] == pattern).sum())
    rows = [{"pattern": pattern, "count": count, "support": count / n}
            for pattern, count in counts.items() if count]
    return pd.DataFrame(rows).sort_values(
        ["support", "pattern"], ascending=[False, True]
    ).reset_index(drop=True)


def build_direction_rules(windows, patterns):
    """Top two support patterns and top two prefix -> outcome rules."""
    if windows is None or windows.empty:
        return pd.DataFrame()
    top_support = patterns.head(2).copy()
    top_support["role"] = "highest_support"

    rows = []
    for _, pattern_row in patterns.iterrows():
        symbols = pattern_row["pattern"].split(",")
        prefix = ",".join(symbols[:3])
        prefix_count = int(
            (windows["input_1"] + "," + windows["input_2"] + "," + windows["input_3"] == prefix)
            .sum()
        )
        confidence = pattern_row["count"] / prefix_count if prefix_count else 0.0
        rows.append({
            "antecedent": prefix,
            "outcome": symbols[-1],
            "rule": f"[{prefix}] -> [{symbols[-1]}]",
            "pattern": pattern_row["pattern"],
            "pattern_count": pattern_row["count"],
            "prefix_count": prefix_count,
            "support": pattern_row["support"],
            "confidence": confidence,
        })
    rules = pd.DataFrame(rows).sort_values(
        ["confidence", "pattern"], ascending=[False, True]
    ).head(2).reset_index(drop=True)
    return pd.concat([
        top_support.assign(role="highest_support"),
        rules.assign(role="highest_confidence"),
    ], ignore_index=True)


def evaluate_direction_holdout(bars, config, flat_5, thresholds):
    """Evaluate locked rules after Oct 23 only if later complete bars exist."""
    holdout_dates = sorted(set(bars["session_date"]) - set(
        bars[bars["session_date"] <= config["main_end"]]["session_date"]
    ))
    if not holdout_dates:
        return pd.DataFrame(), "not tested: no post-Oct-23 bars in the repository"
    holdout = bars[bars["session_date"].isin(holdout_dates)].copy()
    windows, _, holdout_thresholds = build_direction_windows(holdout, {
        **config,
        "main_start": holdout_dates[0],
        "main_end": holdout_dates[-1],
    })
    if windows is None or windows.empty:
        return pd.DataFrame(), "not tested: no complete post-Oct-23 windows"
    return windows, "holdout available"


def main():
    config = load_config()
    bars = pd.read_parquet(PROCESSED / "intraday_bars.parquet")
    stage_data, stage_cutoffs = build_stage_sequences(bars, config)
    if stage_data.empty:
        raise SystemExit("No eligible stage-volume sequences passed the coverage checks.")

    sequences = stage_data["sequence"].str.split(",", expand=False).tolist()
    stage_patterns = build_stage_patterns(sequences)
    stage_rules = build_stage_rules(stage_patterns, sequences)

    stage_data.to_csv(PROCESSED / "stage_seq_data.csv", index=False)
    stage_sequences = (stage_data["sequence"].value_counts().rename_axis("sequence")
                       .reset_index(name="count"))
    stage_sequences["support"] = stage_sequences["count"] / len(stage_data)
    stage_sequences = stage_sequences.sort_values(
        ["support", "sequence"], ascending=[False, True]
    ).reset_index(drop=True)
    stage_sequences.to_csv(PROCESSED / "stage_sequences.csv", index=False)
    stage_patterns.to_csv(PROCESSED / "stage_patterns.csv", index=False)
    stage_rules.to_csv(PROCESSED / "stage_rules.csv", index=False)
    stage_cutoffs.to_csv(PROCESSED / "stage_sequence_cutoffs.csv", index=False)

    config["phase3_stage_sequence_cutoffs"] = {
        row["stage"]: [float(row["low_medium_cutoff"]),
                       float(row["medium_high_cutoff"])]
        for _, row in stage_cutoffs.iterrows()
    }

    print(f"Eligible stage sequences: {len(stage_data):,}")
    print("\nStage cutoffs:")
    print(stage_cutoffs.to_string(index=False))
    print("\nTop length 3-5 stage patterns:")
    print(stage_patterns[stage_patterns["length"].between(3, 5)].head(10).to_string(index=False))
    print("\nSequential rules:")
    print(stage_rules.to_string(index=False))

    # Q4 extension: use locked discovery thresholds and label only if fresh data exists.
    direction_windows, flat_5, direction_thresholds = build_direction_windows(bars, config)
    if direction_windows.empty:
        direction_patterns = pd.DataFrame()
        direction_rules = pd.DataFrame()
        pd.DataFrame([{
            "status": "not tested",
            "reason": "No complete eligible direction windows in the discovery period",
        }]).to_csv(PROCESSED / "direction_holdout_evaluation.csv", index=False)
    else:
        direction_patterns = build_direction_patterns(direction_windows[
            direction_windows["session_date"] <= config["main_end"]
        ])
        direction_rules = build_direction_rules(
            direction_windows[direction_windows["session_date"] <= config["main_end"]],
            direction_patterns,
        )
        direction_windows[direction_windows["session_date"] <= config["main_end"]].to_csv(
            PROCESSED / "direction_windows.csv", index=False
        )
        direction_patterns.to_csv(PROCESSED / "direction_patterns.csv", index=False)
        direction_rules.to_csv(PROCESSED / "direction_rules.csv", index=False)
        pd.DataFrame([{"discovery_end": config["main_end"], **direction_thresholds}]).to_csv(
            PROCESSED / "direction_thresholds.csv", index=False
        )
        config["phase3_direction_thresholds"] = {
            "discovery_end": config["main_end"],
            "five_minute_flat_threshold": float(flat_5),
            "next_15_minute_flat_threshold": float(direction_thresholds["next_15_minute_flat_threshold"]),
        }
        print(f"\nQ4 discovery direction windows: {len(direction_windows[direction_windows['session_date'] <= config['main_end']]):,}")
        if not (bars["session_date"] > config["main_end"]).any():
            pd.DataFrame([{
                "status": "not tested",
                "reason": "No post-Oct-23 bars are present in the repository",
            }]).to_csv(PROCESSED / "direction_holdout_evaluation.csv", index=False)

    if not (bars["session_date"] > config["main_end"]).any() and not (PROCESSED / "direction_holdout_evaluation.csv").exists():
        pd.DataFrame([{
            "status": "not tested",
            "reason": "No post-Oct-23 bars are present in the repository",
        }]).to_csv(PROCESSED / "direction_holdout_evaluation.csv", index=False)

    save_config(config)


if __name__ == "__main__":
    main()
