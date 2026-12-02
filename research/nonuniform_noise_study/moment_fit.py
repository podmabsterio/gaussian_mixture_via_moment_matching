"""Pilot moment fits with Gaussian test functions at data-dependent scales."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist


def responses(x, centers, scales):
    u = (x[None, :, :] - centers[:, None, :]) / scales[:, None, None]
    radius2 = np.sum(u**2, axis=2)
    kernel = np.exp(-0.5 * radius2)
    # The pilot draws its centers from the fit sample, once without replacement.
    denom = x.shape[0] - 1
    return (
        (kernel.sum(axis=1) - 1) / denom,
        np.einsum("jn,jnd->jd", kernel, u) / denom,
        (np.sum(kernel * (radius2 / x.shape[1] - 1), axis=1) + 1) / denom,
    )


def gaussian_responses(centers, scales, means, variances, masses):
    shift = means[None, :, :] - centers[:, None, :]
    distance2 = np.sum(shift**2, axis=2)
    scale2 = scales[:, None] ** 2
    total = scale2 + variances
    d = centers.shape[1]
    zero = masses * (scale2 / total) ** (0.5 * d) * np.exp(-0.5 * distance2 / total)
    first = zero * (scales[:, None] / total)
    radial = zero * (scale2 / total) * (distance2 / (d * total) - 1.0)
    return zero.sum(axis=1), np.einsum("jk,jkd->jd", first, shift), radial.sum(axis=1)


def _probe_centers(x, initial, rng, design, count):
    if design == "random":
        return x[rng.choice(len(x), count, replace=False)]
    distance = cdist(x, initial[0])
    labels = distance.argmin(axis=1)
    priority = np.exp(-0.5 * (distance.min(axis=1) / initial[3]) ** 2)
    groups = np.unique(labels)
    selected = []
    for group in groups:
        choices = np.flatnonzero(labels == group)
        weights = priority[choices] + 1e-8
        selected.extend(rng.choice(choices, min(len(choices), count // len(groups)),
                                   replace=False, p=weights / weights.sum()))
    if len(selected) < count:
        available = np.setdiff1d(np.arange(len(x)), selected)
        selected.extend(rng.choice(available, count - len(selected), replace=False))
    return x[np.array(selected)]


def _solve_moment_model(x, initial, residual):
    means, variances, mix, scale_reference = initial
    k, d = means.shape

    def unpack(theta):
        return theta[: k * d].reshape(k, d), np.exp(2 * theta[k * d: k * (d + 1)]), theta[-k:]

    minimum = np.min(x, axis=0) - scale_reference
    maximum = np.max(x, axis=0) + scale_reference
    lower = np.r_[np.tile(minimum, k), np.full(k, np.log(0.20 * scale_reference)), np.full(k, 1e-5)]
    upper = np.r_[np.tile(maximum, k), np.full(k, np.log(3.00 * scale_reference)), np.full(k, 1.50)]
    starting = np.r_[means.ravel(), 0.5 * np.log(variances), 0.75 * mix]
    fit = least_squares(lambda theta: residual(unpack(theta)),
                        np.clip(starting, lower + 1e-9, upper - 1e-9),
                        bounds=(lower, upper), max_nfev=65, ftol=1e-7)
    return unpack(fit.x), fit.status


def fit_moments(x, initial, seed, blocks, adaptive=False, design="random", factor=0.8,
                neighbors=65, n_centers=48, model_responses=gaussian_responses,
                *, diagnostics=None):
    d = x.shape[1]
    scale_reference = initial[3]
    centers = _probe_centers(x, initial, np.random.default_rng(seed), design, n_centers)
    if adaptive:
        distances = cdist(centers, x)
        kth = np.partition(distances, neighbors, axis=1)[:, neighbors]
        scales = np.clip(kth / np.sqrt(d), 0.40 * scale_reference, 1.35 * scale_reference)
    else:
        scales = np.full(n_centers, factor * scale_reference)

    # Integrated response of the first test to an affine slope scales as s^(d+1).
    ratio = 1.6
    affine_factor = ratio ** (-(d + 1))
    observed = responses(x, centers, scales)
    if blocks == "affine":
        observed_large = responses(x, centers, ratio * scales)[1]
        observed = observed[0], observed[1] - affine_factor * observed_large, observed[2]

    def residual_vector(values):
        zero, first, radial = values
        if blocks == "zero":
            return zero
        if blocks == "radial":
            return radial
        first = first.ravel() / np.sqrt(d)
        if blocks == "standard":
            return np.r_[zero, first]
        return np.r_[first, np.sqrt(3.0) * radial]

    target = residual_vector(observed)

    def residual(params):
        model = model_responses(centers, scales, *params)
        if blocks == "affine":
            first_large = model_responses(centers, ratio * scales, *params)[1]
            model = model[0], model[1] - affine_factor * first_large, model[2]
        return (residual_vector(model) - target) * 100.0

    (means, variances, masses), status = _solve_moment_model(x, initial, residual)
    if diagnostics is not None:
        diagnostics["solver_limit"] = int(status == 0)
    return means, variances, masses / masses.sum()


def compensated_holdout(x, centers, scales):
    offsets = (x[None, :, :] - centers[:, None, :]) / scales[:, None, None]
    distance2 = np.sum(offsets**2, axis=2)
    kernel = np.exp(-0.5 * distance2)
    radial = distance2 / x.shape[1] - 1.0
    values = np.concatenate((offsets, radial[:, :, None]), axis=2) * kernel[:, :, None]
    mean = np.mean(values, axis=1)
    standard_error = np.std(values, axis=1, ddof=1) / np.sqrt(len(x))
    return mean, standard_error


def prepare_compensated_folds(x, seed, initializer):
    rng = np.random.default_rng(seed)
    first, second = np.array_split(rng.permutation(len(x)), 2)
    design = []
    for points, evaluating in ((x[first], x[second]), (x[second], x[first])):
        fold_initial = initializer(points, seed)
        centers = _probe_centers(points, fold_initial, rng, "near", 24)
        scales = np.full(len(centers), 0.8 * fold_initial[3])
        target, standard_error = compensated_holdout(evaluating, centers, scales)
        design.append((centers, scales, target, standard_error))
    centers, scales, target, standard_error = (np.concatenate(parts) for parts in zip(*design))
    # Avoid near-zero estimates for windows with very few contributing points.
    floor = np.maximum(0.25 * np.median(standard_error, axis=0), 1e-6)
    return centers, scales, target, np.maximum(standard_error, floor)


def huber_window_residual(residual, threshold):
    """Residual transform whose half squared norm equals block Huber loss."""
    norm = np.linalg.norm(residual, axis=1)
    clipped = norm > threshold
    ratio = threshold / norm[clipped]
    transformed = residual.copy()
    transformed[clipped] *= np.sqrt(ratio * (2.0 - ratio))[:, None]
    return transformed, clipped


def fit_compensated_folds(x, initial, design, standardize=False, threshold=None):
    centers, scales, target, standard_error = design
    d = x.shape[1]
    family_weights = np.r_[np.full(d, 1 / np.sqrt(d)), np.sqrt(3.0)]
    weights = family_weights / standard_error if standardize else 100.0 * family_weights

    def by_window(params):
        _, first, radial = gaussian_responses(centers, scales, *params)
        return (np.column_stack((first, radial)) - target) * weights

    def residual(params):
        values = by_window(params)
        if threshold is not None:
            values, _ = huber_window_residual(values, threshold)
        return values.ravel()

    (means, variances, masses), status = _solve_moment_model(x, initial, residual)
    clipped = 0.0
    if threshold is not None:
        _, mask = huber_window_residual(by_window((means, variances, masses)), threshold)
        clipped = float(mask.mean())
    diagnostics = {"clipped_windows": clipped, "solver_limit": int(status == 0)}
    return (means, variances, masses / masses.sum()), diagnostics
