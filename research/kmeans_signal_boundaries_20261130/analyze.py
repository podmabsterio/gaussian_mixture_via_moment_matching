"""Summarize replayable per-dataset results with pointwise uncertainty."""

import argparse
import csv
import gzip
from collections import defaultdict
from math import sqrt

# isort: split
from study import HERE, INERTIA_RTOL, THRESHOLDS, Case, load_plan

# isort: split
import numpy as np

MODES = ("r1", "r10", "r50", "truth", "designed")


def read_samples(stage):
    groups = defaultdict(list)
    with gzip.open(HERE / f"{stage}_samples.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            case = Case(row.pop("family"), float(row.pop("x")), float(row.pop("y")))
            groups[case].append({key: float(value) for key, value in row.items() if value != ""})
    return groups


def values(group, col):
    return np.array([row[col] for row in group])


def max_errors(group, mode):
    return np.maximum.reduce([values(group, f"{mode}_err{i}") for i in range(3)])


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    middle = (p + z * z / (2 * n)) / denom
    half = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0., middle - half), min(1., middle + half)


def paired_contrast(first, second):
    """First minus second, percentile interval from resampling paired dataset indices."""
    diff = first.astype(int) - second.astype(int)
    n = len(diff)
    counts = np.bincount(diff + 1, minlength=3)
    rng = np.random.default_rng(832506)
    simulated = rng.multinomial(n, counts / n, size=50000)
    low, high = np.quantile((simulated[:, 2] - simulated[:, 0]) / n, [0.025, 0.975])
    return float(diff.mean()), float(low), float(high), int(counts[2]), int(counts[0])


def summarize_group(case, group):
    n = len(group)
    modes = MODES if case.family == "local" else MODES[:-1]
    row = {"family": case.family, "x": case.x, "y": case.y, "datasets": n,
           "mean_n_background": values(group, "n_background").mean(),
           "empty_component_2": int(np.sum(values(group, "n2") == 0)),
           "max_iterations": int(values(group, "max_iterations").max())}
    hits = values(group, "best_hit_1")
    have_hit = np.isfinite(hits)
    for mode in modes:
        inertia = values(group, f"{mode}_inertia_n")
        errors = max_errors(group, mode)
        miss_main = errors > THRESHOLDS[1]
        row[f"{mode}_miss_component_2"] = int(np.sum(values(group, f"{mode}_err2") > THRESHOLDS[1]))
        row[f"{mode}_mechanism"] = int(values(group, f"{mode}_mechanism").sum())
        row[f"{mode}_mechanism_with_miss"] = int(np.sum(miss_main & values(group, f"{mode}_mechanism").astype(bool)))
        row[f"{mode}_median_inertia_n"] = float(np.median(inertia))
        row[f"{mode}_median_max_error"] = float(np.median(errors))
        for i, threshold in enumerate(THRESHOLDS):
            k = int(np.sum(errors > threshold))
            prefix = f"{mode}_t{i}"
            row[f"{prefix}_misses"] = k
            row[f"{prefix}_rate"] = k / n
            row[f"{prefix}_low"], row[f"{prefix}_high"] = wilson(k, n)
        tolerance = INERTIA_RTOL * np.maximum(inertia[have_hit], hits[have_hit])
        difference = inertia[have_hit] - hits[have_hit]
        misses_with_hit = miss_main[have_hit]
        row[f"{mode}_miss_lower_inertia"] = int(np.sum(misses_with_hit & (difference < -tolerance)))
        row[f"{mode}_miss_higher_inertia"] = int(np.sum(misses_with_hit & (difference > tolerance)))
        row[f"{mode}_miss_tie_inertia"] = int(np.sum(misses_with_hit & (np.abs(difference) <= tolerance)))
        row[f"{mode}_miss_no_hit_found"] = int(np.sum(miss_main & ~have_hit))

    if case.family == "local":
        row["designed_median_gap_vs_truth_inertia_n"] = float(np.median(
            values(group, "designed_inertia_n") - values(group, "truth_inertia_n")))
    r1, r10, r50 = (max_errors(group, mode) > THRESHOLDS[1] for mode in ("r1", "r10", "r50"))
    for name, first, second in (("r1_r50", r1, r50), ("r10_r50", r10, r50)):
        for suffix, value in zip(("delta", "low", "high", "first_only", "second_only"),
                                 paired_contrast(first, second), strict=True):
            row[f"{name}_{suffix}"] = value
    return row


def write_csv(filename, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with (HERE / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def analyze(stage):
    plan, cases = load_plan(stage)
    groups = read_samples(stage)
    assert set(groups) == set(cases)
    rows = [summarize_group(case, groups[case]) for case in cases]
    assert all(row["datasets"] == plan["repeats"] for row in rows)
    write_csv(f"{stage}_summary.csv", rows)
    print(f"{stage}: {len(rows)} conditions x {plan['repeats']} independent datasets per condition")
    pair_rows = []
    for case in cases:
        if case.family in ("affine", "wave"):
            uniform = Case("uniform", case.x)
            if uniform not in groups:
                continue
            group, control = groups[case], groups[uniform]
            np.testing.assert_array_equal(values(group, "repeat"), values(control, "repeat"))
            profile_miss = max_errors(group, "r50") > THRESHOLDS[1]
            control_miss = max_errors(control, "r50") > THRESHOLDS[1]
            delta, low, high, profile_only, uniform_only = paired_contrast(profile_miss, control_miss)
            pair_rows.append({"family": case.family, "x": case.x, "y": case.y, "datasets": len(group),
                              "delta": delta, "low": low, "high": high, "profile_only": profile_only,
                              "uniform_only": uniform_only})
    if pair_rows:
        write_csv(f"{stage}_profile_contrasts.csv", pair_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    analyze(parser.parse_args().stage)
