"""Check the generators, recorded data, and a small independent replay of the fits."""

from itertools import permutations

# isort: split
from analyze import MODES, max_errors, read_samples, values, wilson
from study import (
    MAX_ITER,
    THRESHOLDS,
    Case,
    background_quantile,
    base_draws,
    fit,
    generate,
    load_plan,
    record,
)

# isort: split
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def verify_generators():
    u = np.linspace(0, 1, 1001)
    for a in (0, 0.4, 0.8, 0.98):
        affine = background_quantile(u, "affine", a)
        wave = background_quantile(u, "wave", a)
        np.testing.assert_allclose((affine + 1) / 2 + a * (affine**2 - 1) / 4, u, rtol=0, atol=4e-15)
        np.testing.assert_allclose((wave + 1) / 2 + a * np.sin(np.pi * wave) / (2 * np.pi), u, rtol=0, atol=4e-15)
        assert np.all(np.diff(affine) > 0) and np.all(np.diff(wave) > 0)
    draws = base_draws(1839, 0, 800)
    clean, labels, means, _ = generate(Case("clean"), draws)
    np.testing.assert_allclose(pdist(means), 5)
    inner_mask = draws[2] < 0.45
    for family in ("uniform", "affine", "wave", "disk"):
        points, labels_noisy, means_noisy, center = generate(Case(family, 0.45, 0.8), draws)
        np.testing.assert_array_equal(labels_noisy == 3, inner_mask)
        np.testing.assert_array_equal(points[~inner_mask], clean[~inner_mask])
        np.testing.assert_array_equal(labels_noisy[~inner_mask], labels[~inner_mask])
        np.testing.assert_array_equal(means_noisy, means)
        if family == "disk":
            np.testing.assert_allclose(np.linalg.norm(points[inner_mask] - center, axis=1) ** 2,
                                       0.4**2 * draws[3][inner_mask, 0])
        else:
            low, high = means.min(axis=0) - 3, means.max(axis=0) + 3
            assert np.all((points[inner_mask] >= low) & (points[inner_mask] <= high))
            np.testing.assert_allclose((points[inner_mask, 1] - low[1]) / (high[1] - low[1]), draws[3][inner_mask, 1])
    np.testing.assert_allclose(wilson(0, 32), [0, 1.959963984540054**2 / (32 + 1.959963984540054**2)])


def verify_replay(case, repeat, plan, saved):
    draws = base_draws(plan["data_seed"], repeat, plan["n"])
    points, labels, means, disk_center = generate(case, draws)
    rerun = record(case, repeat, points, labels, means, disk_center, plan["start_seed"])
    for key, value in rerun.items():
        if key not in ("family", "x", "y"):
            np.testing.assert_allclose(saved[key], value, rtol=1e-12, atol=1e-12, err_msg=f"{case} {key}")

    first = fit(points, "k-means++", int(saved["start_seed"]))
    pair_cost = cdist(points, first.cluster_centers_, "sqeuclidean")
    assert np.array_equal(pair_cost.argmin(axis=1), first.labels_)
    np.testing.assert_allclose(pair_cost.min(axis=1).mean(), saved["r1_inertia_n"], rtol=1e-12)
    centroids = np.array([points[first.labels_ == k].mean(axis=0) for k in range(3)])
    np.testing.assert_allclose(centroids, first.cluster_centers_, atol=1e-12)
    candidates = [np.linalg.norm(first.cluster_centers_[list(order)] - means, axis=1) for order in permutations(range(3))]
    matched = min(candidates, key=lambda distance: distance @ distance) / pdist(means).min()
    np.testing.assert_allclose(matched, [saved[f"r1_err{i}"] for i in range(3)], atol=1e-12)
    for n_init in (10, 50):
        reference = KMeans(n_clusters=3, init="k-means++", n_init=n_init, random_state=int(saved["start_seed"]),
                           algorithm="lloyd", max_iter=MAX_ITER, tol=0).fit(points)
        np.testing.assert_allclose(reference.inertia_ / len(points), saved[f"r{n_init}_inertia_n"], rtol=1e-12)


def verify_stage(stage):
    plan, cases = load_plan(stage)
    groups = read_samples(stage)
    assert set(groups) == set(cases)
    n = plan["repeats"]
    for case, rows in groups.items():
        np.testing.assert_array_equal(values(rows, "repeat"), np.arange(n))
        np.testing.assert_array_equal(sum(values(rows, label) for label in ("n0", "n1", "n2", "n_background")), plan["n"])
        assert values(rows, "max_iterations").max() < MAX_ITER
        for mode in MODES if case.family == "local" else MODES[:-1]:
            assert np.all(np.isfinite(max_errors(rows, mode)))
        for prior, current in (("r1", "r10"), ("r10", "r50")):
            assert np.all(values(rows, f"{prior}_inertia_n") >= values(rows, f"{current}_inertia_n"))
        for i, threshold in enumerate(THRESHOLDS):
            hit = values(rows, f"best_hit_{i}")
            miss = values(rows, f"best_miss_{i}")
            n_miss = values(rows, f"random_misses_{i}")
            assert np.all((0 <= n_miss) & (n_miss <= 50))
            assert np.all(np.isfinite(hit[n_miss < 50])) and np.all(np.isfinite(miss[n_miss > 0]))
            assert np.all(hit[max_errors(rows, "r50") <= threshold] <= values(rows, "r50_inertia_n")[max_errors(rows, "r50") <= threshold])
            assert np.all(miss[max_errors(rows, "r50") > threshold] <= values(rows, "r50_inertia_n")[max_errors(rows, "r50") > threshold])
        if case.family in ("affine", "wave") and Case("uniform", case.x) in groups:
            uniform = groups[Case("uniform", case.x)]
            for col in ("repeat", "n0", "n1", "n2", "n_background", "start_seed"):
                np.testing.assert_array_equal(values(rows, col), values(uniform, col))
    exemplars = {case.family: case for case in cases}
    for case in exemplars.values():
        verify_replay(case, n - 1, plan, groups[case][-1])
    print(f"{stage}: {len(groups) * n} rows checked, {len(exemplars)} datasets replayed, "
          f"largest Lloyd iteration count {max(values(rows, 'max_iterations').max() for rows in groups.values()):.0f}")


if __name__ == "__main__":
    pilot, _ = load_plan("pilot")
    confirm, _ = load_plan("confirm")
    assert len({pilot["data_seed"], pilot["start_seed"], confirm["data_seed"], confirm["start_seed"]}) == 4
    verify_generators()
    with threadpool_limits(limits=1):
        verify_stage("pilot")
        verify_stage("confirm")
