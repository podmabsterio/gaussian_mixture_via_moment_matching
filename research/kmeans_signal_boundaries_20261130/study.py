"""Paired synthetic study of k-means recovery at the true K=3."""

import argparse
import csv
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

# On Windows each worker imports both BLAS libraries before it enters batch().
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
THRESHOLDS = (1 / 4, 1 / 3, 2 / 5)
RESTARTS = (1, 10, 50)
BACKGROUND_WEIGHTS = (0.42, 0.33, 0.25)
DISK_RADIUS = 0.4
MAX_ITER = 500
INERTIA_RTOL = 1e-8


@dataclass(frozen=True)
class Case:
    family: str
    x: float = 0.0
    y: float = 0.0


def load_plan(stage):
    plan = json.loads((HERE / f"{stage}_plan.json").read_text(encoding="utf-8"))
    if stage == "pilot":
        cases = [
            *(Case("rare", w) for w in plan["rare_weight"]),
            *(Case("wide", s) for s in plan["wide_sd"]),
            *(Case("local", d) for d in plan["local_separation"]),
            Case("clean"),
        ]
        for e in plan["background_fraction"]:
            cases.append(Case("uniform", e))
            for a in plan["profile_amplitude"]:
                cases.extend((Case("affine", e, a), Case("wave", e, a)))
        cases.extend(Case("disk", e, d) for d in plan["disk_distance"] for e in plan["disk_fraction"])
    else:
        cases = [Case(family, *coordinates) for family, group in plan["cases"].items() for coordinates in group]
    assert len(cases) == len(set(cases))
    return plan, cases


def triangle(side):
    return side * np.array([[0.5, -1 / np.sqrt(12)], [0, 1 / np.sqrt(3)], [-0.5, -1 / np.sqrt(12)]])


def model(case):
    """Ground truth means, component weights, standard deviations, and contamination rate."""
    equal = (1 / 3,) * 3
    unit = np.ones(3)
    if case.family == "rare":
        w = case.x
        return triangle(6), ((1 - w) / 2, (1 - w) / 2, w), unit, 0.0
    if case.family == "wide":
        return np.array([[-2., 0.], [2., 0.], [0., 7.]]), equal, np.array([1, 1, case.x]), 0.0
    if case.family == "local":
        d = case.x
        return np.array([[-d, 0.], [0., 0.], [d, 0.]]), equal, unit, 0.0
    return triangle(5), BACKGROUND_WEIGHTS, unit, case.x


def base_draws(data_seed, repeat, n):
    rng = np.random.default_rng(np.random.SeedSequence([data_seed, repeat]))
    return rng.random(n), rng.standard_normal((n, 2)), rng.random(n), rng.random((n, 2))


def background_quantile(u, family, a):
    """x-coordinate z in [-1, 1]; the second coordinate stays uniform."""
    if family == "affine":
        # Invert F(z) = (z + 1)/2 + a*(z*z - 1)/4 via a stable quadratic root.
        return -1 + 4 * u / (1 - a + np.sqrt((1 - a) ** 2 + 4 * a * u))
    if family == "wave":
        low, high = np.full_like(u, -1.), np.ones_like(u)
        for _ in range(48):
            mid = (low + high) / 2
            cdf = (mid + 1 + a * np.sin(np.pi * mid) / np.pi) / 2
            low, high = np.where(cdf < u, mid, low), np.where(cdf < u, high, mid)
        return (low + high) / 2
    return 2 * u - 1


def generate(case, draws):
    means, weights, scales, eps = model(case)
    label_u, normal, mask_u, noise_u = draws
    labels = np.searchsorted(np.cumsum(weights)[:-1], label_u)
    points = means[labels] + scales[labels, None] * normal
    mask = mask_u < eps
    disk_center = None
    if case.family == "disk":
        disk_center = means[1] + [0, 5 * case.y]
        angle = 2 * np.pi * noise_u[mask, 1]
        radius = DISK_RADIUS * np.sqrt(noise_u[mask, 0])
        points[mask] = disk_center + radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    elif eps:
        low, high = means.min(axis=0) - 3, means.max(axis=0) + 3
        u, v = noise_u[mask].T
        z = background_quantile(u, case.family, case.y)
        points[mask] = low + (high - low) * np.column_stack(((z + 1) / 2, v))
    labels[mask] = 3
    return points, labels, means, disk_center


def fit(points, init, rng=None):
    return KMeans(n_clusters=3, init=init, n_init=1, random_state=rng, algorithm="lloyd",
                  max_iter=MAX_ITER, tol=0).fit(points)


def matched_distances(means, centers, separation):
    squared = cdist(means, centers, "sqeuclidean")
    rows, cols = linear_sum_assignment(squared)
    return np.sqrt(squared[rows, cols]) / separation


def describe(fitted, means, separation, labels, family, disk_center, disk_dimensions=None):
    centers = fitted.cluster_centers_
    distances = matched_distances(means, centers, separation)
    splits_wide = captures_disk = splits_local = False
    if family in ("wide", "local"):
        # Rows are true labels and columns are fitted labels. Test the split-merge structure.
        counts = np.bincount(labels * 3 + fitted.labels_, minlength=9).reshape(3, 3)
        merged = np.argmax(counts[0])
        other = np.arange(3) != merged
        split_merge = (
            merged == np.argmax(counts[1]) and np.all(counts[[0, 1], merged] > counts[[0, 1]].sum(axis=1) / 2)
            and np.all(np.argmax(counts[:, other], axis=0) == 2)
            and np.all(counts[2, other] >= 0.1 * counts[2].sum())
        )
        splits_wide = family == "wide" and split_merge
        splits_local = family == "local" and split_merge
    if disk_center is not None:
        captures_disk = np.any(np.linalg.norm((centers - disk_center)[:, :disk_dimensions], axis=1) <= DISK_RADIUS)
    return (*distances, fitted.inertia_ / len(labels), int(fitted.n_iter_),
            int(splits_wide or splits_local or captures_disk))


FIELDS = ("err0", "err1", "err2", "inertia_n", "iterations", "mechanism")


def record(case, repeat, points, labels, means, disk_center, start_seed, *, solve=fit,
           disk_dimensions=None, projected=False):
    separation = pdist(means).min()
    seed = int(np.random.SeedSequence([start_seed, repeat]).generate_state(1)[0])
    rng = np.random.RandomState(seed)

    def metrics(init, random_state=None):
        fitted = solve(points, init, random_state)
        result = describe(fitted, means, separation, labels, case.family, disk_center, disk_dimensions)
        if projected:
            result += (matched_distances(means[:, :2], fitted.cluster_centers_[:, :2], separation).max(),)
        return result

    fields = (*FIELDS, "plane_max") if projected else FIELDS
    standard = np.empty((max(RESTARTS), len(fields)))
    for i in range(len(standard)):
        standard[i] = metrics("k-means++", rng)

    selected = {f"r{k}": standard[np.argmin(standard[:k, 3])] for k in RESTARTS}
    selected["truth"] = metrics(means)
    if case.family == "local":
        d = case.x
        designed = np.zeros_like(means)
        designed[:, 0] = [-d / 2, d - 0.8, d + 0.8]
        selected["designed"] = metrics(designed)

    all_results = np.vstack([standard, selected["truth"], *([selected["designed"]] if "designed" in selected else [])])
    row = {"family": case.family, "x": case.x, "y": case.y, "repeat": repeat, "start_seed": seed}
    counts = np.bincount(labels, minlength=4)
    row.update(zip(("n0", "n1", "n2", "n_background"), counts, strict=True))
    row["r10_index"] = int(np.argmin(standard[:10, 3])) + 1
    row["r50_index"] = int(np.argmin(standard[:, 3])) + 1
    row["max_iterations"] = int(all_results[:, 4].max())
    for config, values in selected.items():
        row.update(zip((f"{config}_{name}" for name in fields), values, strict=True))
    max_error = all_results[:, :3].max(axis=1)
    for i, threshold in enumerate(THRESHOLDS):
        hit = max_error <= threshold
        row[f"random_misses_{i}"] = int((~hit[:max(RESTARTS)]).sum())
        row[f"best_hit_{i}"] = np.min(all_results[hit, 3], initial=np.inf)
        row[f"best_miss_{i}"] = np.min(all_results[~hit, 3], initial=np.inf)
    return row


def batch(job, *, plan, cases):
    with threadpool_limits(limits=1):
        rows = []
        for repeat in job:
            draws = base_draws(plan["data_seed"], repeat, plan["n"])
            for case in cases:
                points, labels, means, disk_center = generate(case, draws)
                rows.append(record(case, repeat, points, labels, means, disk_center, plan["start_seed"]))
        return rows


def case_from_row(row):
    return Case(row["family"], float(row["x"]), float(row["y"]))


def read_checkpoint(path, keys, cases, plan, decode):
    rows = []
    try:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != keys:
                raise ValueError(f"Unexpected checkpoint header in {path}")
            for row in reader:
                if None in row.values():
                    break
                repeat, index = divmod(len(rows), len(cases))
                expected_seed = int(np.random.SeedSequence([plan["start_seed"], repeat]).generate_state(1)[0])
                case = decode(row)
                if repeat >= plan["repeats"] or (case, int(row["repeat"]), int(row["start_seed"])) != (cases[index], repeat, expected_seed):
                    raise ValueError(f"Unexpected checkpoint row for {case}, repeat {repeat}")
                rows.append(row)
    except EOFError:
        # A stopped run may end midway through the last compressed batch.
        pass
    complete = len(rows) // len(cases)
    return complete, rows[:complete * len(cases)]


def sample_keys(projected=False):
    keys = ["family", "x", "y", "repeat", "start_seed", "n0", "n1", "n2", "n_background",
            "r10_index", "r50_index", "max_iterations"]
    fields = (*FIELDS, "plane_max") if projected else FIELDS
    keys += [f"{config}_{name}" for config in ("r1", "r10", "r50", "truth", "designed") for name in fields]
    keys += [f"{name}_{i}" for i in range(len(THRESHOLDS)) for name in ("random_misses", "best_hit", "best_miss")]
    return keys


def run_batches(stage, plan, cases, compute, keys, workers, destination, resume, decode=case_from_row):
    start = perf_counter()
    pending = destination.with_suffix(".inprogress.gz")
    restored, checkpoint = read_checkpoint(pending, keys, cases, plan, decode) if resume else (0, [])
    staging = pending.with_suffix(".resume.gz")
    with gzip.open(staging, "wt", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys)
        writer.writeheader()
        writer.writerows(checkpoint)
    staging.replace(pending)
    repeats = range(restored, plan["repeats"])
    jobs = [repeats[offset:offset + 2] for offset in range(0, len(repeats), 2)]
    print(f"{stage}: {restored} restored repeats, {len(repeats)} to compute", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for i, results in enumerate(pool.map(compute, jobs), start=1):
            with gzip.open(pending, "at", encoding="utf-8", newline="") as out:
                csv.DictWriter(out, fieldnames=keys).writerows(results)
            if i == 1 or i % 4 == 0 or i == len(jobs):
                print(f"{stage}: {i}/{len(jobs)} batches, {len(cases)} conditions, {perf_counter()-start:.1f} s", flush=True)
    pending.replace(destination)


def run(stage, workers, destination, resume=False):
    plan, cases = load_plan(stage)
    compute = partial(batch, plan=plan, cases=cases)
    run_batches(stage, plan, cases, compute, sample_keys(), workers, destination, resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true", help="Resume from the complete repeats in an interrupted output.")
    args = parser.parse_args()
    run(args.stage, args.workers, args.output or HERE / f"{args.stage}_samples.csv.gz", args.resume)


if __name__ == "__main__":
    sys.exit(main())
