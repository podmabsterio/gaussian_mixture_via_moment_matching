"""Check dimension generators, compare with public KMeans, and audit the saved summaries."""

import argparse
import csv
from numbers import Real
from pathlib import Path

# isort: split
from analyze import MODES, values
from dimension import (
    DimensionCase,
    LloydRuns,
    decode_case,
    dimension_draws,
    generate_dimension,
    load_dimension_plan,
)
from dimension_analyze import read_dimension_samples
from study import DISK_RADIUS, HERE, MAX_ITER, Case, fit, generate, model, record

# isort: split
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits


def check_generators(plan):
    draws = dimension_draws(plan["data_seed"], 0, plan["n"], max(plan["dimensions"]))
    case = Case("wide", 3.25)
    plane, expected_labels, _, _ = generate(case, draws[0])
    for d in plan["dimensions"]:
        points, labels, means, _ = generate_dimension(DimensionCase(case, d), draws)
        np.testing.assert_array_equal(points[:, :2], plane)
        np.testing.assert_array_equal(labels, expected_labels)
        np.testing.assert_allclose(pdist(means), [4, np.sqrt(53), np.sqrt(53)])
        np.testing.assert_array_equal(points[:, 2:], draws[1][:, :d - 2] * model(case)[2][labels, None])

    control = Case("uniform", 0.75)
    for family in ("affine", "wave"):
        altered = Case(family, 0.75, 0.8)
        clean, _, _, _ = generate_dimension(DimensionCase(Case("clean"), 50), draws)
        plain, tags, _, _ = generate_dimension(DimensionCase(control, 50), draws)
        profile, labels, _, _ = generate_dimension(DimensionCase(altered, 50), draws)
        box, box_labels, _, _ = generate_dimension(DimensionCase(altered, 50, "box"), draws)
        mask = tags == 3
        np.testing.assert_array_equal(tags, labels)
        np.testing.assert_array_equal(box_labels, labels)
        np.testing.assert_array_equal(clean[~mask], profile[~mask])
        np.testing.assert_array_equal(plain[:, 1:], profile[:, 1:])
        np.testing.assert_array_equal(clean[:, 2:], profile[:, 2:])
        np.testing.assert_array_equal(box[:, :2], profile[:, :2])
        np.testing.assert_array_equal(box[~mask], profile[~mask])
        assert np.abs(box[mask, 2:]).max() <= np.sqrt(3)
        np.testing.assert_allclose(np.var(box[mask, 2:]), 1, atol=0.03)

    disk = Case("disk", 0.02, 4)
    disk_points, labels, means, center = generate_dimension(DimensionCase(disk, 50), draws)
    ball_points, ball_labels, _, ball_center = generate_dimension(DimensionCase(disk, 50, "ball"), draws)
    np.testing.assert_allclose(cdist(means, [center]).min(), 20)
    np.testing.assert_array_equal(center, ball_center)
    np.testing.assert_array_equal(labels, ball_labels)
    mask = labels == 3
    np.testing.assert_array_equal(disk_points[~mask], ball_points[~mask])
    np.testing.assert_array_equal(disk_points[:, 2:], draws[1])
    np.testing.assert_allclose(np.linalg.norm(ball_points[mask] - center, axis=1), DISK_RADIUS * draws[4][mask] ** (1 / 50))
    assert np.all(np.linalg.norm(disk_points[mask, :2] - center[:2], axis=1) <= DISK_RADIUS)


def check_public_estimator(case, repeat, plan, saved=None):
    draws = dimension_draws(plan["data_seed"], repeat, plan["n"], max(plan["dimensions"]))
    points, labels, means, center = generate_dimension(case, draws)
    args = (case.base, repeat, points, labels, means, center, plan["start_seed"])
    kwargs = {"projected": True, "disk_dimensions": 2 if case.regime == "shared" else None}
    reference = record(*args, solve=fit, **kwargs)
    actual = saved if saved is not None else record(*args, solve=LloydRuns(points), **kwargs)
    for key, expected in reference.items():
        if key not in ("x", "y") and isinstance(expected, Real):
            np.testing.assert_allclose(actual[key], expected, rtol=1e-10, atol=1e-11, err_msg=f"{case} {key}")


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(plan, cases, groups):
    summary = {decode_case(row): row for row in read_csv(HERE / "dimension_summary.csv")}
    assert set(groups) == set(cases) == set(summary)
    n = plan["repeats"]
    thresholds = (0.25, 1 / 3, 0.4)
    local_max = 0
    for case in cases:
        group, aggregates = groups[case], summary[case]
        np.testing.assert_array_equal(values(group, "repeat"), np.arange(n))
        actual_max = max(row["max_iterations"] for row in group)
        assert actual_max < MAX_ITER
        local_max = max(local_max, actual_max)
        reference = groups[DimensionCase(case.base, 2)]
        for col in ("n0", "n1", "n2", "n_background", "start_seed"):
            np.testing.assert_array_equal(values(group, col), values(reference, col))
        for row in group:
            assert row["r1_inertia_n"] >= row["r10_inertia_n"] >= row["r50_inertia_n"]
        modes = MODES if case.base.family == "local" else MODES[:-1]
        for mode in modes:
            for i, threshold in enumerate(thresholds):
                k = sum(any(row[f"{mode}_err{j}"] > threshold for j in range(3)) for row in group)
                prefix = f"{mode}_t{i}"
                assert k == int(aggregates[f"{prefix}_misses"])
                ci = binomtest(k, n).proportion_ci(0.95, method="wilson")
                np.testing.assert_allclose([float(aggregates[f"{prefix}_low"]), float(aggregates[f"{prefix}_high"])], ci, atol=1e-12)
            plane = sum(row[f"{mode}_plane_max"] > 1 / 3 for row in group)
            assert plane == int(aggregates[f"{mode}_plane_misses"])

    contrasts = read_csv(HERE / "dimension_contrasts.csv")
    for row in contrasts:
        case = decode_case(row)
        ref_fields = {key.removeprefix("reference_"): value for key, value in row.items() if key.startswith("reference_")}
        other = decode_case(ref_fields)
        mode = row["mode"]
        left, right = [], []
        for first, second in zip(groups[case], groups[other], strict=True):
            left.append(max(first[f"{mode}_err{i}"] for i in range(3)) > 1 / 3)
            right.append(max(second[f"{mode}_err{i}"] for i in range(3)) > 1 / 3)
        diffs = [int(a) - int(b) for a, b in zip(left, right, strict=True)]
        assert (diffs.count(1), diffs.count(-1)) == (int(row["target_only"]), int(row["control_only"]))
        assert sum(diffs) / n == float(row["delta"])
        assert float(row["low"]) <= float(row["high"])
    print(f"Audited {len(cases) * n} saved rows, all Wilson intervals, and {len(contrasts)} paired differences. "
          f"Maximum Lloyd iterations: {local_max:.0f}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    plan, cases = load_dimension_plan()
    check_generators(plan)
    exemplars = (DimensionCase(Case("rare", 0.02), 2), DimensionCase(Case("disk", 0.025, 2.5), 10, "ball"),
                 DimensionCase(Case("wide", 3.25), 30), DimensionCase(Case("local", 14), 50),
                 DimensionCase(Case("affine", 0.75, 0.8), 50, "box"),
                 DimensionCase(Case("wave", 0.90, 0.8), 50), DimensionCase(Case("disk", 0.02, 4), 50))
    groups = None if args.smoke else read_dimension_samples()
    repeat = 0 if args.smoke else plan["repeats"] - 1
    with threadpool_limits(limits=1):
        for case in exemplars:
            saved = None if groups is None else groups[case][repeat]
            check_public_estimator(case, repeat, plan, saved)
    print(f"Generator checks and {len(exemplars)} direct public KMeans replays passed.")
    if groups is not None:
        audit(plan, cases, groups)


if __name__ == "__main__":
    main()
