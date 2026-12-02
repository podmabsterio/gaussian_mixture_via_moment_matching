"""Paired project-estimator fits at d=30 with saved per-dataset checkpoints."""

import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT)]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from dimension import DimensionCase, dimension_draws, generate_dimension
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from study import Case, model
from threadpoolctl import threadpool_limits

from src_np.gmm import MomentGaussianMixtureModel, SmoothEMGaussianMixtureModel

METHODS = ("em_km", "mom_km", "em_oracle", "mom_oracle", "smooth")
THRESHOLD = 1 / 3


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def seed(base, repeat):
    return int(np.random.SeedSequence([base, repeat]).generate_state(1)[0])


def empirical(x, labels):
    groups = [x[labels == k] for k in range(3)]
    counts = np.array([len(group) for group in groups])
    if np.any(counts < 2):
        raise ValueError(f"Cannot estimate a spherical initialization from counts {counts.tolist()}")
    means = np.stack([group.mean(axis=0) for group in groups])
    variances = np.array([np.mean((group - mu)**2) for group, mu in zip(groups, means, strict=True)])
    if np.any(variances <= 0):
        raise ValueError("Nonpositive empirical variance")
    return means, variances, counts / counts.sum()


def max_error(truth, found):
    if len(found) < len(truth):
        return None
    sq = cdist(truth, found, "sqeuclidean")
    i, j = linear_sum_assignment(sq)
    return float(np.sqrt(sq[i, j].max()) / pdist(truth).min())


def log_density(x, params):
    means, variances, weights = params
    sq = cdist(x, means, "sqeuclidean")
    return logsumexp(np.log(weights) - x.shape[1] / 2 * np.log(2 * np.pi * variances) - sq / (2 * variances), axis=1)


def fitted_params(fit, method):
    v = fit.covariances_ if method.startswith("em_") else fit.sigmas_**2
    all_params = (fit.means_, v, fit.weights_)
    if not all(np.all(np.isfinite(par)) for par in all_params) or np.any(v <= 0) or np.any(fit.weights_ < 0):
        raise ValueError("Invalid fitted mixture parameters")
    cutoff = fit.active_weight_tol if method == "smooth" else 0.0
    keep = fit.weights_ > cutoff
    if not keep.any():
        raise ValueError("No active components")
    weights = fit.weights_[keep]
    return fit.means_[keep], v[keep], weights / weights.sum()


def score_fit(fit, method, true_means, test, test_log_truth):
    params = fitted_params(fit, method)
    error = max_error(true_means, params[0])
    diffs = test_log_truth - log_density(test, params)
    if not np.all(np.isfinite(diffs)):
        raise ValueError("Nonfinite test log-density difference")
    return {"k": len(params[0]), "max_error": error, "recovered": error is not None and error <= THRESHOLD,
            "forward_kl": float(diffs.mean()), "test_mc_se": float(diffs.std(ddof=1) / np.sqrt(len(diffs))),
            "params": [a.tolist() for a in params], "publishable": True}


def make_estimator(method, initial, bandwidth, random_state, plan):
    if method == "smooth":
        return SmoothEMGaussianMixtureModel(random_state=random_state, **plan["smooth"])
    means, variances, weights = initial
    if method.startswith("em_"):
        return GaussianMixture(n_components=3, covariance_type="spherical", n_init=1, init_params="random",
                               weights_init=weights.copy(), means_init=means.copy(), precisions_init=1/variances,
                               max_iter=200, reg_covar=1e-6, random_state=random_state)
    return MomentGaussianMixtureModel(n_components=3, n_init=1, n_first_moments=plan["d"], s_values=[bandwidth],
                                      init={"means": means, "weights": weights, "sigmas": np.sqrt(variances)},
                                      random_state=random_state, **plan["moment"])


def one_fit(method, x, initial, bandwidth, random_state, plan, true_means, test, test_log_truth):
    start = perf_counter()
    caught = []
    try:
        if method != "smooth" and initial is None:
            raise ValueError("Missing empirical initialization")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator = make_estimator(method, initial, bandwidth, random_state, plan).fit(x)
            result = score_fit(estimator, method, true_means, test, test_log_truth)
        convergence = getattr(estimator, "converged_", None)
        result["converged"] = None if convergence is None else bool(convergence)
        if method == "smooth":
            result["k_initial"] = estimator.history_[0].metadata["n_components"]
        if method.startswith("mom_"):
            result["probe_indices"] = estimator.base_leave_out_indices_.tolist()
            result["bandwidth"] = float(estimator.s_values[0])
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        result = {"k": None, "max_error": None, "recovered": False, "forward_kl": None,
                  "publishable": False, "failure": f"{type(exc).__name__}: {exc}"}
    result["warnings"] = list(dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in caught))
    result["seconds"] = perf_counter() - start
    return result


def dataset(name, case, repeat, plan, draws, test_u, test_z):
    x, labels, means, _ = generate_dimension(DimensionCase(case, plan["d"]), draws)
    _, weights, scales, _ = model(case)
    truth = means, scales**2, np.asarray(weights)
    test_labels = np.searchsorted(np.cumsum(weights)[:-1], test_u)
    test = means[test_labels] + scales[test_labels, None] * test_z
    test_log_truth = log_density(test, truth)
    random_state = seed(plan["fit_seed"], repeat)
    km = KMeans(n_clusters=3, n_init=plan["kmeans_restarts"], algorithm="lloyd", tol=0,
                max_iter=500, random_state=random_state).fit(x)
    starts = {"km": empirical(x, km.labels_)}
    try:
        starts["oracle"] = empirical(x, labels)
    except ValueError:
        starts["oracle"] = None
    bandwidth = 0.8 * float(np.median(np.sqrt(starts["km"][1])))
    fit_results = {method: one_fit(method, x, starts.get(method.rsplit("_", 1)[-1]), bandwidth,
                                   random_state, plan, means, test, test_log_truth) for method in METHODS}
    return {"condition": name, "repeat": repeat, "fit_seed": random_state,
            "n_background": int(np.count_nonzero(labels == 3)), "kmeans_inertia": float(km.inertia_),
            "starts": {key: None if params is None else {"params": [a.tolist() for a in params],
                       "max_error": max_error(means, params[0])} for key, params in starts.items()},
            "fits": fit_results}


def replicate(repeat, *, plan, names):
    with threadpool_limits(limits=1):
        draws = dimension_draws(plan["train_seed"], repeat, plan["n"], plan["d"])
        rng = np.random.default_rng(np.random.SeedSequence([plan["test_seed"], repeat]))
        test_u = rng.random(plan["n_test"])
        test_z = rng.standard_normal((plan["n_test"], plan["d"]))
        return [dataset(name, Case(*plan["cases"][name]), repeat, plan, draws, test_u, test_z) for name in names]


def write_json(path, rows):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run_manifest(plan):
    sources = [Path(__file__).resolve(), HERE.parent / "dimension.py", HERE.parent / "study.py",
               *sorted((ROOT / "src_np").rglob("*.py"))]
    return {
        "plan": plan,
        "python": list(sys.version_info[:3]),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
        "source_sha256": {path.relative_to(ROOT).as_posix(): sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
                          for path in sources},
    }


def prepare_output(output, manifest, resume):
    path = output / "run.json"
    if resume:
        if not path.is_file() or read_json(path) != manifest:
            raise ValueError(f"{output} has no matching run manifest. Use a new output directory.")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(path, manifest)


def read_checkpoint(path, repeat, plan):
    rows = read_json(path)
    expected = [(name, repeat, seed(plan["fit_seed"], repeat), METHODS) for name in plan["cases"]]
    found = [(row["condition"], row["repeat"], row["fit_seed"], tuple(row["fits"])) for row in rows]
    if found != expected:
        raise ValueError(f"Checkpoint does not contain the expected paired results: {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=HERE / "plan.json")
    parser.add_argument("--initial-component-rule", choices=("fixed", "sqrt"),
                        help="Override the Smooth EM initialization rule from the plan.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.smoke and args.resume:
        parser.error("--smoke and --resume are mutually exclusive")
    plan = read_json(args.plan)
    if args.initial_component_rule is not None:
        plan["smooth"]["initial_component_rule"] = args.initial_component_rule
    if args.smoke:
        for key, value in zip(("train_seed", "test_seed", "fit_seed"), plan["smoke_seeds"], strict=True):
            plan[key] = value
        prepare_output(args.output, run_manifest(plan), resume=False)
        rows = replicate(0, plan=plan, names=("clean", "affine"))
        for row in rows:
            print(row["condition"], {key: (round(fit["seconds"], 2), fit.get("k"), fit.get("failure"))
                                    for key, fit in row["fits"].items()}, flush=True)
        write_json(args.output / "smoke.json", rows)
        if any(not fit["publishable"] for row in rows for fit in row["fits"].values()):
            raise RuntimeError("At least one smoke fit failed; see smoke.json")
        return

    prepare_output(args.output, run_manifest(plan), resume=args.resume)
    folder = args.output / "checkpoints"
    folder.mkdir(exist_ok=True)
    start = perf_counter()
    repeats = [r for r in range(plan["repeats"]) if not (folder / f"{r:02d}.json").exists()]
    names = tuple(plan["cases"])
    worker = partial(replicate, plan=plan, names=names)
    with ProcessPoolExecutor(args.workers) as pool:
        for repeat, rows in zip(repeats, pool.map(worker, repeats), strict=True):
            write_json(folder / f"{repeat:02d}.json", rows)
            print(f"saved repeat {repeat}: {perf_counter()-start:.1f}s", flush=True)
    combined = [row for repeat in range(plan["repeats"])
                for row in read_checkpoint(folder / f"{repeat:02d}.json", repeat, plan)]
    write_json(args.output / "samples.json", combined)


if __name__ == "__main__":
    main()
