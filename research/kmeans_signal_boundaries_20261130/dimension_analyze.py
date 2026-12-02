"""Aggregate the dimension study and compute paired between-condition contrasts."""

import csv
import gzip
from collections import defaultdict

# isort: split
from analyze import (
    MODES,
    max_errors,
    paired_contrast,
    summarize_group,
    values,
    wilson,
    write_csv,
)
from dimension import DIMENSION_DATA, DimensionCase, decode_case, load_dimension_plan
from study import THRESHOLDS, Case

# isort: split
import numpy as np


def read_dimension_samples(path=DIMENSION_DATA):
    groups = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            condition = decode_case(row)
            for field in ("d", "regime", "family", "x", "y"):
                del row[field]
            groups[condition].append({key: float(value) for key, value in row.items() if value})
    return groups


def case_fields(case):
    return {"d": case.d, "regime": case.regime, "family": case.base.family, "x": case.base.x, "y": case.base.y}


def summarize(case, group):
    row = {**case_fields(case), **summarize_group(case.base, group)}
    for mode in MODES if case.base.family == "local" else MODES[:-1]:
        plane = values(group, f"{mode}_plane_max")
        k = int(np.sum(plane > THRESHOLDS[1]))
        low, high = wilson(k, len(group))
        row.update({f"{mode}_plane_misses": k, f"{mode}_plane_rate": k / len(group),
                    f"{mode}_plane_low": low, f"{mode}_plane_high": high,
                    f"{mode}_plane_median": float(np.median(plane))})
    return row


def compare(groups, kind, case, reference):
    target, control = groups[case], groups[reference]
    np.testing.assert_array_equal(values(target, "repeat"), values(control, "repeat"))
    modes = MODES if case.base.family == "local" else MODES[:-1]
    base = {"contrast": kind, **case_fields(case), "reference_d": reference.d,
            "reference_regime": reference.regime, "reference_family": reference.base.family,
            "reference_x": reference.base.x, "reference_y": reference.base.y, "datasets": len(target)}
    for mode in modes:
        first = max_errors(target, mode) > THRESHOLDS[1]
        second = max_errors(control, mode) > THRESHOLDS[1]
        delta, low, high, target_only, control_only = paired_contrast(first, second)
        yield dict(base, mode=mode, delta=delta, low=low, high=high, target_only=target_only, control_only=control_only)


def aggregate():
    plan, cases = load_dimension_plan()
    groups = read_dimension_samples()
    assert set(groups) == set(cases)
    assert all(len(group) == plan["repeats"] for group in groups.values())
    write_csv("dimension_summary.csv", [summarize(case, groups[case]) for case in cases])
    contrasts = []
    for case in cases:
        if case.regime == "shared" and case.d != 2:
            contrasts.extend(compare(groups, "dimension_vs_2", case, DimensionCase(case.base, 2)))
        elif case.regime != "shared":
            contrasts.extend(compare(groups, "regime_vs_shared", case, DimensionCase(case.base, case.d)))
        if case.base.family in ("affine", "wave"):
            control = DimensionCase(Case("uniform", case.base.x), case.d, case.regime)
            contrasts.extend(compare(groups, "profile_vs_uniform", case, control))
    write_csv("dimension_contrasts.csv", contrasts)
    print(f"{len(cases)} dimension cells x {plan['repeats']} datasets; {len(contrasts)} paired contrasts")


if __name__ == "__main__":
    aggregate()
