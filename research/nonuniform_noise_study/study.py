"""Paired synthetic study of spherical signal recovery with unknown background."""

import argparse
import csv
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from scipy.stats import chi2, t
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from research.nonuniform_noise_study.moment_fit import (
    fit_compensated_folds,
    fit_moments,
    prepare_compensated_folds,
)
from src_np.gmm import MomentGaussianMixtureModel, SmoothEMGaussianMixtureModel

WEIGHTS = np.array([0.42, 0.33, 0.25])
PILOT_SEED = 2026112700
CONFIRM_SEED = 2026120000
PILOT = {
    "clean": ("uniform", 0.00, 5, 2, 800, False),
    "uniform": ("uniform", 0.45, 5, 2, 800, False),
    "affine": ("affine", 0.45, 5, 2, 800, False),
    "wave": ("wave", 0.45, 5, 2, 800, False),
    "edge": ("edge", 0.45, 5, 2, 800, False),
    "gaussian": ("gaussian", 0.45, 5, 2, 800, False),
    "affine60": ("affine", 0.60, 5, 2, 800, False),
}

MOMENT = {
    "zero_fixed": {"blocks": "zero"},
    "standard_fixed": {"blocks": "standard"},
    "comp_fixed": {"blocks": "comp"},
    "affine_fixed": {"blocks": "affine"},
    "radial_fixed": {"blocks": "radial"},
    "comp_near": {"blocks": "comp", "design": "near"},
    "affine_near": {"blocks": "affine", "design": "near"},
    "comp_adapt": {"blocks": "comp", "adaptive": True},
    "affine_adapt": {"blocks": "affine", "adaptive": True},
    "radial_adapt": {"blocks": "radial", "adaptive": True},
    "comp_adapt_near": {"blocks": "comp", "adaptive": True, "design": "near"},
    "affine_adapt_near": {"blocks": "affine", "adaptive": True, "design": "near"},
    "radial_adapt_near": {"blocks": "radial", "adaptive": True, "design": "near"},
}
SMOOTH = {"smooth_default": {}}
for capacity, fraction, penalty in itertools.product((6, 12), (0.025, 0.065, 0.12), (0.10, 0.65, 2.0)):
    SMOOTH[f"smooth_{capacity}_{fraction:g}_{penalty:g}"] = {
        "initial_components": capacity, "target_neighbor_fraction": fraction,
        "regularization": penalty, "n_design_points": 160, "max_steps": 6,
        "internal_steps": 4, "weight_steps": 60,
    }

BASE = ("em3", "em5", "em_uniform", "repo_moment", "soft_0.55", "soft_0.85", "soft_1.25",
        "loo_0.55", "loo_0.70", "loo_0.85", "em_q")
LOCALITY_BACKGROUNDS = {"band", "patches", "skew_smooth", "bridge_between", "bridge_away"}


def sample_signal(rng, n, means, variances):
    labels = rng.choice(len(means), n, p=WEIGHTS)
    return means[labels] + rng.normal(size=(n, means.shape[1])) * np.sqrt(variances[labels, None]), labels


def sample_background(rng, n, kind, low, high, separation):
    d = len(low)
    if kind == "hotspot":
        if d != 2:
            raise ValueError("The hotspot background is two-dimensional")
        tight = rng.random(n) < 0.60
        points = rng.uniform(low, high, size=(n, d))
        center = [0.5 * separation + 1.9, -separation / np.sqrt(12) + 0.25]
        points[tight] = rng.normal(size=(tight.sum(), d)) * [0.42, 0.56] + center
        return points
    if kind in LOCALITY_BACKGROUNDS:
        if d != 2:
            raise ValueError("The locality challenge backgrounds are two-dimensional")
        return sample_locality_background(rng, n, kind, separation)
    if kind == "gaussian":
        labels = rng.choice(2, size=n, p=[0.60, 0.40])
        means = np.zeros((2, d))
        means[:, :2] = separation * np.array([[0.28, 0.20], [-0.30, -0.07]])
        return means[labels] + rng.normal(size=(n, d)) * np.array([2.4, 3.2])[labels, None]
    if kind == "edge":
        low = low.copy()
        low[0] += 2.75
    x = rng.uniform(low, high, size=(n, d))
    if kind in {"affine", "wave"}:
        pending = np.arange(n)
        while len(pending):
            z = 2 * (x[pending, 0] - low[0]) / (high[0] - low[0]) - 1
            density = z if kind == "affine" else np.cos(np.pi * z)
            pending = pending[rng.random(len(pending)) * 1.8 > 1 + 0.8 * density]
            x[pending, 0] = rng.uniform(low[0], high[0], size=len(pending))
    return x


def sample_locality_background(rng, n, kind, separation):
    if kind == "band":
        angle = np.pi / 5
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        return (rng.normal(size=(n, 2)) * np.array([3.8, 1.15])) @ rotation + [0.15, 0.35]
    if kind == "patches":
        labels = rng.choice(3, n, p=[0.46, 0.34, 0.20])
        means = np.array([[-2.8, 0.1], [1.1, 1.3], [2.8, -2.5]])
        scales = np.array([[1.6, 2.8], [2.8, 1.35], [1.3, 2.0]])
        return means[labels] + scales[labels] * rng.normal(size=(n, 2))
    if kind == "skew_smooth":
        u, v, z = rng.normal(size=(3, n))
        skew = 2.5 * np.abs(u) + 0.95 * v - 1.65
        return np.column_stack((skew, 0.35 * skew + 2.5 * z))
    along = rng.uniform(-0.42 * separation, 0.42 * separation, size=n)
    height = rng.normal(-separation / np.sqrt(12), 0.34, size=n)
    if kind == "bridge_away":
        height -= 3.4
    return np.column_stack((along, height))


def data(config, seed, n_test):
    kind, epsilon, separation, d, n, rotate = config
    train_rng, test_rng, rotation_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    means = np.zeros((3, d))
    means[:, :2] = separation * np.array([[0.5, -1 / np.sqrt(12)], [0, 1 / np.sqrt(3)],
                                          [-0.5, -1 / np.sqrt(12)]])
    variances = np.array([0.8, 1.0, 1.2]) ** 2 if rotate else np.ones(3)
    x, _ = sample_signal(train_rng, n, means, variances)
    noise_mask = train_rng.random(n) < epsilon
    low, high = means.min(axis=0) - 3, means.max(axis=0) + 3
    x[noise_mask] = sample_background(train_rng, noise_mask.sum(), kind, low, high, separation)
    test, labels = sample_signal(test_rng, n_test, means, variances)
    if rotate:
        orthogonal, _ = np.linalg.qr(rotation_rng.normal(size=(d, d)))
        shift = rotation_rng.uniform(-2, 2, d)
        x, test, means = (points @ orthogonal + shift for points in (x, test, means))
    return x, test, labels, (means, variances, WEIGHTS)


def joint_logpdf(x, params):
    means, variances, weights = params
    distance2 = cdist(x, means, "sqeuclidean")
    return (np.log(np.maximum(weights, 1e-300))
            - 0.5 * x.shape[1] * np.log(2 * np.pi * variances)
            - 0.5 * distance2 / variances)


def init(x, seed):
    fit = KMeans(n_clusters=3, n_init=5, random_state=seed).fit(x)
    err = np.sum((x - fit.cluster_centers_[fit.labels_])**2, axis=1) / x.shape[1]
    weights = np.bincount(fit.labels_) / len(x)
    variances = np.array([err[fit.labels_ == j].mean() for j in range(3)])
    scale = np.sqrt(np.median(variances))
    return fit.cluster_centers_, variances, weights, float(scale)


def em_fit(x, seed, count=3, initial=None):
    if initial is None:
        options = {"n_init": 5}
    else:
        means, variances, weights, _ = initial
        options = {"n_init": 1, "means_init": means, "precisions_init": 1 / variances,
                   "weights_init": weights}
    fitted = GaussianMixture(n_components=count, covariance_type="spherical",
                             max_iter=200, reg_covar=1e-4, random_state=seed, **options).fit(x)
    return fitted.means_, fitted.covariances_, fitted.weights_


def narrowest(params, count=3):
    means, variances, weights = params
    index = np.argsort(variances)[:count]
    return means[index], variances[index], weights[index] / weights[index].sum()


def uniform_logpdf(x, low, high):
    inside = np.all((x >= low) & (x <= high), axis=1)
    return np.where(inside, -np.log(high - low).sum(), -np.inf)


def em_background(x, initial, kind="uniform", quantile=0.0, return_score=False):
    means, variances, mix, scale = initial
    low, high = np.quantile(x, [quantile, 1 - quantile], axis=0)
    if kind in {"affine", "wave", "edge"}:
        # The known-family control uses the generator's axis, never its parameters.
        z = np.clip(2 * (x[:, 0] - low[0]) / (high[0] - low[0]) - 1, -1, 1)
        feature = np.cos(np.pi * z) if kind == "wave" else z
    else:
        feature = np.zeros(len(x))
    fixed = uniform_logpdf(x, low, high)
    candidates = []
    for start in (0.15, 0.45, 0.65):
        current = (means.copy(), 0.70 * variances, (1 - start) * mix)
        noise, amp, previous = start, 0.0, -np.inf
        for _ in range(120):
            log_scores = np.c_[joint_logpdf(x, current), np.log(noise) + fixed + np.log1p(amp * feature)]
            normalizer = logsumexp(log_scores, axis=1)
            value = float(normalizer.mean())
            responsibility = np.exp(log_scores - normalizer[:, None])
            current = m_step(x, responsibility[:, :-1], scale, normalize=False)
            background_resp = responsibility[:, -1]
            noise = max(1e-5, float(background_resp.mean()))
            current = (*current[:2], current[2] / current[2].sum() * (1 - noise))
            if kind in {"affine", "wave"}:
                deriv = np.dot(background_resp, feature / (1 + amp * feature))
                curvature = np.dot(background_resp, (feature / (1 + amp * feature)) ** 2)
                amp = np.clip(amp + deriv / max(curvature, 1e-8), -0.97, 0.97)
            if abs(value - previous) < 2e-7:
                break
            previous = value
        log_scores = np.c_[joint_logpdf(x, current), np.log(noise) + fixed + np.log1p(amp * feature)]
        candidates.append((logsumexp(log_scores, axis=1).mean(), current))
    objective, fitted = max(candidates, key=lambda item: item[0])
    signal = (*fitted[:2], fitted[2] / fitted[2].sum())
    return (objective, signal) if return_score else signal


def em_rotated_background(x, initial, affine):
    """Fit a rectangular background with orientation estimated from the sample."""
    if x.shape[1] != 2:
        raise ValueError("Rotated rectangle control is two-dimensional")
    angles = np.arange(90) * (np.pi / 180)
    rotations = np.array([[[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]] for a in angles])
    projected = x @ rotations
    areas = np.prod(np.ptp(projected, axis=1), axis=1)
    rotation = rotations[np.argmin(areas)]
    if not affine:
        means, variances, weights = em_background(x @ rotation, (initial[0] @ rotation, *initial[1:]))
        return means @ rotation.T, variances, weights
    best = None
    # Allow a slope along either fitted axis and select by training likelihood.
    for basis in (rotation, rotation[:, ::-1]):
        value, (means, variances, weights) = em_background(
            x @ basis, (initial[0] @ basis, *initial[1:]), kind="affine", return_score=True,
        )
        if best is None or value > best[0]:
            best = value, (means @ basis.T, variances, weights)
    return best[1]


def m_step(x, weights, scale, correction=1.0, normalize=True):
    totals = np.maximum(weights.sum(axis=0), 1e-10)
    means = weights.T @ x / totals[:, None]
    sqdiff = cdist(x, means, "sqeuclidean")
    variances = correction * np.sum(weights * sqdiff, axis=0) / (x.shape[1] * totals)
    variances = np.clip(variances, (0.2 * scale)**2, (3.0 * scale)**2)
    return means, variances, totals / (totals.sum() if normalize else len(x))


def window_em(x, initial, radius, hard):
    current = initial[:3]
    scale = initial[3]
    d = x.shape[1]
    cutoff = radius**2 * d
    correction = chi2.cdf(cutoff, d) / chi2.cdf(cutoff, d + 2) if hard else 1 + 1 / cutoff
    for _ in range(120):
        score = joint_logpdf(x, current)
        responsibility = np.exp(score - logsumexp(score, axis=1, keepdims=True))
        standardized = cdist(x, current[0], "sqeuclidean") / current[1]
        window = standardized <= cutoff if hard else np.exp(-0.5 * standardized / cutoff)
        weighted = responsibility * window
        # An empty hard window retains its previous component for this update.
        empty = weighted.sum(axis=0) < 1e-8
        if np.any(empty):
            weighted[:, empty] = responsibility[:, empty]
        updated = m_step(x, weighted, scale, correction)
        if np.any(empty):
            updated[0][empty] = current[0][empty]
            updated[1][empty] = current[1][empty]
        if max(np.max(np.abs(a - b)) for a, b in zip(updated, current)) < 2e-5:
            current = updated
            break
        current = updated
    return current


def density_filter(x, scale, fraction):
    counts = np.exp(-cdist(x, x, "sqeuclidean") / (2 * scale**2)).sum(axis=1) - 1
    retain = int(fraction * len(x))
    return x[np.argsort(counts)[-retain:]]


def fit(name, x, initial, seed, kind, rotated, *, diagnostics=None):
    if name in MOMENT:
        return fit_moments(x, initial, seed, diagnostics=diagnostics, **MOMENT[name])
    if name == "repo_moment":
        model = MomentGaussianMixtureModel(
            n_components=3, n_init=5, s_values=[0.8 * initial[3]], n_test_centers=48,
            n_zero_moments=0, n_first_moments=x.shape[1], n_second_moments=0,
            n_radial_second_moments=1, radial_second_moment_weight=3.0,
            compensated_radial_second_moments=True, leave_one_out=True, random_state=seed,
            max_steps=32,
        ).fit(x)
        return model.means_, model.sigmas_**2, model.weights_
    if name.startswith("smooth_"):
        model_name = name
        if name.startswith("smooth_filter_"):
            _, _, fraction, preset = name.split("_")
            x = density_filter(x, 0.80 * initial[3], float(fraction))
            initial = init(x, seed)
            model_name = {"density": "smooth_12_0.12_0.1", "count": "smooth_6_0.12_0.65"}[preset]
        if name == "smooth_prelabel":
            model_name = "smooth_12_0.12_0.1"
        config = SMOOTH[model_name]
        center = x.mean(axis=0)
        scale = np.sqrt(np.var(x, axis=0).mean())
        if config:
            config = {**config, "base_variance": (0.70 * initial[3] / scale)**2}
        model = SmoothEMGaussianMixtureModel(random_state=seed, **config).fit((x - center) / scale)
        if name == "smooth_prelabel":
            params = next(step.parameters for step in reversed(model.history_) if step.phase == "optimization")
            return params.means * scale + center, params.covariances[:, 0, 0] * scale**2, params.weights
        return model.means_ * scale + center, (model.sigmas_ * scale)**2, model.weights_
    if name == "em3":
        return em_fit(x, seed)
    if name == "em_shared":
        return em_fit(x, seed, initial=initial)
    if name == "em5":
        return narrowest(em_fit(x, seed, count=5))
    if name == "em_uniform":
        return em_background(x, initial)
    if name in {"em_rotated_uniform", "em_rotated_affine"}:
        return em_rotated_background(x, initial, affine=name == "em_rotated_affine")
    if name.startswith("box_"):
        return em_background(x, initial, quantile=float(name.split("_")[1]))
    if name.startswith(("soft_", "hard_")):
        family, radius = name.split("_")
        return window_em(x, initial, float(radius), family == "hard")
    if name.startswith("loo_"):
        filtered = density_filter(x, 0.80 * initial[3], float(name.split("_")[1]))
        return em_fit(filtered, seed)
    if name == "em_q" and kind == "gaussian":
        return narrowest(em_fit(x, seed, count=5))
    if name == "em_q" and kind in {"affine", "wave"} and not rotated:
        return em_background(x, initial, kind)
    raise ValueError(f"Unexpected model or scenario: {name}, {kind}, rotation={rotated}")


def score(predicted, truth, test, labels, truth_log, n):
    scores = joint_logpdf(test, predicted)
    kl = float(np.mean(truth_log - logsumexp(scores, axis=1)))
    ari = adjusted_rand_score(labels, scores.argmax(axis=1))
    centers, variances, weights = predicted
    distance = cdist(truth[0], centers) / np.sqrt(truth[1][:, None])
    active = np.flatnonzero(weights * n >= 1)
    matched = 0
    center_max = 10.0
    if len(active):
        rows, cols = linear_sum_assignment(distance[:, active])
        cols = active[cols]
        var_error = np.abs(variances[cols] / truth[1][rows] - 1)
        weight_error = np.abs(weights[cols] - truth[2][rows])
        matched = int(np.sum((distance[rows, cols] <= 0.5) & (var_error <= 0.25) & (weight_error <= 0.05)))
        if len(rows) == 3:
            center_max = float(distance[rows, cols].max())
    return {"kl": kl, "ari": ari, "k": len(active), "matched": matched, "center_max": center_max}


def bridge_score(predicted, truth, n, away):
    centers, _, weights = predicted
    # Signal components 0 and 2 are the endpoints of the bridge in data().
    truth_means, truth_variances, _ = truth
    active = centers[weights * n >= 1]
    distance = cdist(truth_means, active) / np.sqrt(truth_variances[:, None])
    rows, columns = linear_sum_assignment(distance)
    by_signal = dict(zip(rows, distance[rows, columns]))
    recovered = all(by_signal.get(i, np.inf) <= 0.75 for i in (0, 2))
    along = truth_means[0] - truth_means[2]
    length = np.linalg.norm(along)
    tangent = along / length
    midpoint = 0.5 * (truth_means[0] + truth_means[2])
    normal = truth_means[1] - midpoint
    normal /= np.linalg.norm(normal)
    center = midpoint - 3.4 * normal if away else midpoint
    offsets = active - center
    occupies = ((np.abs(offsets @ tangent) <= 0.22 * length)
                & (np.abs(offsets @ normal) <= 0.7)).any()
    return {"bridge_recovered": int(recovered), "bridge_center": int(occupies)}


def run_one(job, signal_start=False):
    name, config, seed, n_test, models = job
    with threadpool_limits(limits=1):
        x, test, labels, truth = data(config, seed, n_test)
        truth_log = logsumexp(joint_logpdf(test, truth), axis=1)
        initial = init(x, seed)
        if signal_start:
            means, variances, weights = truth
            initial = (means.copy(), variances.copy(), weights.copy(), initial[3])
        folds = None
        rows = []
        for model in models:
            if model == "em_q" and (config[0] in {"uniform", "edge"} or config[-1]):
                continue
            started = time.perf_counter()
            try:
                fit_diagnostics = {}
                if model in {"h5_square", "h5_weighted"} or model.startswith("h5_huber_"):
                    if folds is None:
                        folds = prepare_compensated_folds(x, seed, init)
                    threshold = float(model.removeprefix("h5_huber_")) if model.startswith("h5_huber_") else None
                    pred, fit_diagnostics = fit_compensated_folds(
                        x, initial, folds, standardize=model != "h5_square", threshold=threshold,
                    )
                else:
                    pred = fit(model, x, initial, seed, config[0], config[-1],
                               diagnostics=fit_diagnostics)
                seconds = time.perf_counter() - started
                metrics = score(pred, truth, test, labels, truth_log, len(x))
                metrics.update(fit_diagnostics)
                if config[0].startswith("bridge_"):
                    metrics.update(bridge_score(pred, truth, len(x), config[0] == "bridge_away"))
                if not all(np.isfinite(value) for value in metrics.values()):
                    raise FloatingPointError("Nonfinite score")
                rows.append(dict(scenario=name, seed=seed, model=model, error="", seconds=seconds, **metrics))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                rows.append({"scenario": name, "seed": seed, "model": model, "error": repr(error)})
        return rows


def write_summary(output, rows, selection):
    diagnostics = tuple(metric for metric in ("bridge_recovered", "bridge_center", "clipped_windows", "solver_limit")
                        if any(metric in row for row in rows))
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ("scenario", "seed", "model", "kl", "ari", "k", "matched", "center_max", "seconds", *diagnostics, "error")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    results = {}
    for row in rows:
        scenario = results.setdefault(row["scenario"], {})
        scenario.setdefault(row["model"], {})[row["seed"]] = row
    groups, pairs = [], []
    for scenario, models in results.items():
        for name, seeded in models.items():
            good = [row for row in seeded.values() if not row["error"]]
            metrics = ("kl", "ari", "k", "matched", "seconds", *diagnostics)
            means = {key: float(np.mean([row[key] for row in good])) for key in metrics
                     if good and all(key in row for row in good)}
            groups.append(dict(scenario=scenario, model=name, valid=len(good), total=len(seeded),
                               k3=sum(row["k"] == 3 for row in good), **means))
        reference = selection.get("selected") if selection else "comp_adapt"
        if reference not in models:
            continue
        for name, seeded in models.items():
            if name == reference:
                continue
            paired = [(a, seeded[seed]) for seed, a in models[reference].items()
                      if seed in seeded and not a["error"] and not seeded[seed]["error"]]
            if not paired:
                continue
            for metric in ("kl", "ari", "matched", *diagnostics):
                if metric not in paired[0][0] or metric not in paired[0][1]:
                    continue
                delta = np.array([a[metric] - b[metric] for a, b in paired])
                mean = float(delta.mean())
                width = float(t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else None
                pairs.append({
                    "scenario": scenario, "selected": reference, "comparator": name, "metric": metric,
                    "n": len(delta), "difference": mean,
                    "low": None if width is None else mean - width,
                    "high": None if width is None else mean + width,
                    "positive": int((delta > 0).sum()), "negative": int((delta < 0).sum()),
                })
    primary = []
    if selection and selection.get("primary_contrasts"):
        contrasts = selection["primary_contrasts"]
        alpha = 1 - selection["familywise_confidence"]
        for scenario, comparator in contrasts:
            match = next((pair for pair in pairs if pair["scenario"] == scenario
                          and pair["comparator"] == comparator and pair["metric"] == selection["metric"]), None)
            if match is None or match["low"] is None:
                continue
            degrees = match["n"] - 1
            error = (match["difference"] - match["low"]) / t.ppf(0.975, degrees)
            margin = float(t.ppf(1 - alpha / (2 * len(contrasts)), degrees) * error)
            primary.append({**match, "low": match["difference"] - margin, "high": match["difference"] + margin})
    summary = {"groups": groups, "paired": pairs, "familywise_primary": primary}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--test-size", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--diagnostic-signal-start", action="store_true",
                        help="Use true signal parameters only to diagnose initialization effects")
    args = parser.parse_args()
    if min(args.repeats, args.test_size, args.workers) < 1:
        parser.error("--repeats, --test-size and --workers must be positive")
    selection = json.loads(args.selection.read_text(encoding="utf-8")) if args.selection else None
    scenarios = dict(selection["scenarios"] if selection else PILOT)
    group_names = selection.get("seed_groups", {}) if selection else {}
    seed_indexes = {name: index for index, name in enumerate(scenarios)}
    cases = list(scenarios.items())
    if args.only:
        if unknown := set(args.only) - scenarios.keys():
            parser.error(f"unknown scenarios: {sorted(unknown)}")
        cases = [(name, config) for name, config in cases if name in args.only]
    seed_start = args.seed_start
    if seed_start is None:
        seed_start = selection.get("seed_start", CONFIRM_SEED) if selection else PILOT_SEED
    models = args.models or (selection["models"] if selection else (*BASE, *MOMENT, *SMOOTH))
    jobs = [(name, config, seed_start + 1000 * seed_indexes[group_names.get(name, name)] + repeat,
             args.test_size, models)
            for name, config in cases for repeat in range(args.repeats)]
    args.output.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    sources = [here / "study.py", here / "moment_fit.py", *sorted((root / "src_np").rglob("*.py"))]
    manifest = {
        "selection": selection,
        "models": models,
        "cases": dict(cases),
        "first_seeds": {name: seed_start + 1000 * seed_indexes[group_names.get(name, name)]
                        for name, _ in cases},
        "repeats": args.repeats,
        "test_size": args.test_size,
        "diagnostic_signal_start": args.diagnostic_signal_start,
        "python": list(sys.version_info[:3]),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
        "source_sha256": {path.relative_to(root).as_posix(): sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
                          for path in sources},
    }
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        execute = partial(run_one, signal_start=args.diagnostic_signal_start)
        for index, result in enumerate(pool.map(execute, jobs), start=1):
            rows.extend(result)
            if index % 5 == 0 or index == len(jobs):
                print(f"{index}/{len(jobs)} paired datasets", flush=True)
    write_summary(args.output, rows, selection)
    print(f"{len(rows)} fits, {sum(bool(row['error']) for row in rows)} errors", flush=True)


if __name__ == "__main__":
    main()
