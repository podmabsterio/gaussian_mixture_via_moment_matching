"""Run the paired dimension study without replacing the original 2D data."""

import argparse
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

# Set BLAS limits via study before NumPy and sklearn are imported.
# isort: split
from study import (
    DISK_RADIUS,
    HERE,
    MAX_ITER,
    Case,
    case_from_row,
    generate,
    model,
    record,
    run_batches,
    sample_keys,
)

# isort: split
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.cluster._kmeans import _kmeans_plusplus, _kmeans_single_lloyd
from sklearn.utils.extmath import row_norms
from threadpoolctl import threadpool_limits

DIMENSION_DATA = HERE / "dimension_samples.csv.gz"


@dataclass(frozen=True)
class DimensionCase:
    base: Case
    d: int
    regime: str = "shared"


def load_dimension_plan():
    plan = json.loads((HERE / "dimension_plan.json").read_text(encoding="utf-8"))
    base = [Case(family, *xy) for family, group in plan["cases"].items() for xy in group]
    cases = [DimensionCase(case, d) for d in plan["dimensions"] for case in base]
    for d, fraction in plan["box"]:
        cases.extend(DimensionCase(Case(family, fraction, a), d, "box")
                     for family, a in (("uniform", 0), ("affine", 0.8), ("wave", 0.8)))
    for d in plan["ball_dimensions"]:
        cases.extend(DimensionCase(Case("disk", *xy), d, "ball") for xy in plan["ball"])
    assert len(cases) == len(set(cases))
    assert all(DimensionCase(case.base, case.d) in cases for case in cases)
    return plan, cases


def decode_case(row):
    return DimensionCase(case_from_row(row), int(row["d"]), row["regime"])


def dimension_draws(data_seed, repeat, n, max_d):
    streams = np.random.SeedSequence([data_seed, repeat]).spawn(5)
    plane, extras, box, direction, radius = map(np.random.default_rng, streams)
    plane_draws = (plane.random(n), plane.standard_normal((n, 2)), plane.random(n), plane.random((n, 2)))
    return (plane_draws, extras.standard_normal((n, max_d - 2)), box.uniform(-np.sqrt(3), np.sqrt(3), (n, max_d - 2)),
            direction.standard_normal((n, max_d)), radius.random(n))


def generate_dimension(condition, draws, plane=None):
    case, d, regime = condition.base, condition.d, condition.regime
    plane_draws, gaussian, box, direction, radius = draws
    points2, labels, means2, center2 = generate(case, plane_draws) if plane is None else plane
    means = np.pad(means2, ((0, 0), (0, d - 2)))
    mask = labels == 3
    scales = np.r_[model(case)[2], 1.]
    extras = gaussian[:, :d - 2] * scales[labels, None]
    if regime == "box":
        extras[mask] = box[mask, :d - 2]
    points = np.column_stack((points2, extras))
    center = np.pad(center2, (0, d - 2)) if center2 is not None else None
    if regime == "ball":
        vectors = direction[mask, :d]
        unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        points[mask] = center + unit * (DISK_RADIUS * radius[mask, None] ** (1 / d))
    return points, labels, means, center


class LloydRuns:
    """The dense float64 path of sklearn KMeans.fit, with one shared preprocessing pass."""

    def __init__(self, points):
        self.offset = points.mean(axis=0)
        self.x = np.ascontiguousarray(points - self.offset)
        self.norms = row_norms(self.x, squared=True)
        self.weights = np.ones(len(points), dtype=points.dtype)

    def __call__(self, _points, init, rng):
        if isinstance(init, str):
            seeds, _ = _kmeans_plusplus(self.x, 3, self.norms, self.weights, rng)
        else:
            seeds = np.ascontiguousarray(init - self.offset)
        labels, inertia, centers, iterations = _kmeans_single_lloyd(
            self.x, self.weights, seeds, max_iter=MAX_ITER, tol=0, n_threads=1,
        )
        return SimpleNamespace(cluster_centers_=centers + self.offset, labels_=labels,
                               inertia_=inertia, n_iter_=iterations)


def dimension_batch(job, *, plan, cases):
    rows = []
    with threadpool_limits(limits=1):
        for repeat in job:
            draws = dimension_draws(plan["data_seed"], repeat, plan["n"], max(plan["dimensions"]))
            planes = {case: generate(case, draws[0]) for case in dict.fromkeys(c.base for c in cases)}
            for condition in cases:
                points, labels, means, center = generate_dimension(condition, draws, planes[condition.base])
                row = record(condition.base, repeat, points, labels, means, center, plan["start_seed"],
                             solve=LloydRuns(points), disk_dimensions=2 if condition.regime == "shared" else None,
                             projected=True)
                rows.append(dict(row, d=condition.d, regime=condition.regime))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=DIMENSION_DATA)
    args = parser.parse_args()
    if sklearn_version != "1.9.1":
        raise RuntimeError("This optimized Lloyd path was checked against scikit-learn 1.9.1.")
    plan, cases = load_dimension_plan()
    compute = partial(dimension_batch, plan=plan, cases=cases)
    run_batches("dimension", plan, cases, compute, ["d", "regime", *sample_keys(projected=True)],
                args.workers, args.output, args.resume, decode_case)


if __name__ == "__main__":
    main()
