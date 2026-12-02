"""Smooth EM with descent-checked weight updates and regularized diagnostics.

The method estimates the number of active components by simplex weight pruning
rather than receiving the oracle number of components. It uses localized
zeroth and vector first moments. The two modes are the Section 2.5 homogeneous
and Section 3 inhomogeneous procedures from the original interactive prototype.
"""

from __future__ import annotations

from math import ceil, sqrt

import numpy as np

from src_np.bandwidth_selection import select_s_values_by_average_kernel_count
from src_np.iteration import IterationSnapshot, MixtureParameters


class SmoothEMGaussianMixtureModel:
    """Overcomplete smoothed moment/EM estimator for spherical GMMs.

    The default rule, ``initial_component_rule="fixed"``, uses up to
    ``initial_components`` design points (24 by default, or all points when
    ``initial_components=None``). The ``"sqrt"`` rule starts with ceil(sqrt(J))
    components, where J is the number of selected design points.
    ``leave_one_out=True`` excludes each design point's source observation
    from bandwidth calibration and empirical moments.
    ``cap_effective_dimension=True`` bounds the effective dimension estimate
    by the ambient dimension.
    """

    def __init__(
        self,
        initial_components=24,
        mode="inhomogeneous",
        target_neighbor_fraction=1.0 / 6.0,
        target_neighbor_count=None,
        n_design_points=720,
        base_variance=1.0,
        regularization=1.0,
        max_steps=None,
        internal_steps=5,
        n_directions=5,
        min_variance=0.05,
        max_variance=8.0,
        active_weight_tol=1e-8,
        objective_rtol=0.0,
        objective_atol=0.0,
        convergence_patience=2,
        weight_steps=80,
        data_batch_size=4096,
        design_batch_size=512,
        random_state=None,
        # Accepted only for compatibility with older UI declarations.  The
        # laboratory procedure prunes zero weights and never merges components.
        merge_threshold=None,
        *,
        initial_component_rule="fixed",
        leave_one_out=False,
        cap_effective_dimension=False,
    ):
        self.initial_components = initial_components
        self.initial_component_rule = str(initial_component_rule)
        self.mode = str(mode)
        self.target_neighbor_fraction = float(target_neighbor_fraction)
        self.target_neighbor_count = target_neighbor_count
        self.n_design_points = int(n_design_points)
        self.base_variance = float(base_variance)
        self.regularization = float(regularization)
        self.max_steps = max_steps
        self.internal_steps = int(internal_steps)
        self.n_directions = int(n_directions)
        self.min_variance = float(min_variance)
        self.max_variance = float(max_variance)
        self.active_weight_tol = float(active_weight_tol)
        self.objective_rtol = float(objective_rtol)
        self.objective_atol = float(objective_atol)
        self.convergence_patience = int(convergence_patience)
        self.weight_steps = int(weight_steps)
        self.data_batch_size = int(data_batch_size)
        self.design_batch_size = int(design_batch_size)
        self.random_state = random_state
        self.merge_threshold = merge_threshold
        self.leave_one_out = bool(leave_one_out)
        self.cap_effective_dimension = bool(cap_effective_dimension)
        self._validate_configuration()

    def _validate_configuration(self):
        if self.initial_component_rule not in ("fixed", "sqrt"):
            raise ValueError("initial_component_rule must be 'fixed' or 'sqrt'")
        if self.initial_components is not None:
            self.initial_components = int(self.initial_components)
            if self.initial_components < 1:
                raise ValueError("initial_components must be positive or None")
        if self.mode not in ("homogeneous", "inhomogeneous"):
            raise ValueError("mode must be 'homogeneous' or 'inhomogeneous'")
        if (
            not np.isfinite(self.target_neighbor_fraction)
            or not 0 < self.target_neighbor_fraction < 1
        ):
            raise ValueError("target_neighbor_fraction must lie in (0, 1)")
        if self.target_neighbor_count is not None:
            self.target_neighbor_count = float(self.target_neighbor_count)
            if (
                not np.isfinite(self.target_neighbor_count)
                or self.target_neighbor_count <= 0
            ):
                raise ValueError("target_neighbor_count must be finite and positive")
        if self.max_steps is None:
            self.max_steps = 7 if self.mode == "inhomogeneous" else 3
        self.max_steps = int(self.max_steps)
        values = (
            self.regularization,
            self.base_variance,
            self.active_weight_tol,
            self.objective_rtol,
            self.objective_atol,
        )
        if not all(np.isfinite(value) and value >= 0 for value in values):
            raise ValueError(
                "base_variance, regularization, tolerances, and active_weight_tol must be finite and non-negative"
            )
        if self.base_variance <= 0:
            raise ValueError("base_variance must be positive")
        if self.n_design_points < 1 or self.max_steps < 0 or self.internal_steps < 1:
            raise ValueError("invalid design or iteration count")
        if (
            self.n_directions < 1
            or self.weight_steps < 1
            or self.data_batch_size < 1
            or self.design_batch_size < 1
        ):
            raise ValueError("batch sizes and iteration counts must be positive")
        if self.convergence_patience < 1:
            raise ValueError("convergence_patience must be at least one")
        if (
            not np.isfinite(self.min_variance)
            or not np.isfinite(self.max_variance)
            or not 0 < self.min_variance <= self.max_variance
        ):
            raise ValueError("variance bounds must satisfy 0 < min <= max")

    @staticmethod
    def _project_simplex(values):
        values = np.asarray(values, dtype=float).reshape(-1)
        order = np.sort(values)[::-1]
        cssv = np.cumsum(order)
        rho = np.nonzero(order - (cssv - 1) / (np.arange(values.size) + 1) > 0)[0]
        if rho.size == 0:
            return np.full_like(values, 1.0 / values.size)
        theta = (cssv[rho[-1]] - 1.0) / (rho[-1] + 1)
        return np.maximum(values - theta, 0.0)

    @staticmethod
    def _farthest_seeds(points, count, rng):
        """Choose distinct design rows with distance-weighted seeding."""
        count = min(int(count), points.shape[0])
        chosen = np.zeros(points.shape[0], dtype=bool)
        first = int(rng.integers(points.shape[0]))
        indices = [first]
        chosen[first] = True
        minimum_distance = np.sum((points - points[first]) ** 2, axis=1)
        for _ in range(1, count):
            probabilities = minimum_distance.copy()
            probabilities[chosen] = 0.0
            total = float(np.sum(probabilities))
            remaining = np.flatnonzero(~chosen)
            index = (
                int(rng.choice(points.shape[0], p=probabilities / total))
                if total > np.finfo(float).tiny
                else int(rng.choice(remaining))
            )
            indices.append(index)
            chosen[index] = True
            minimum_distance = np.minimum(
                minimum_distance, np.sum((points - points[index]) ** 2, axis=1)
            )
        return points[indices].copy()

    def _initial_component_count(self, design):
        if self.initial_component_rule == "sqrt":
            return ceil(sqrt(design.shape[0]))
        if self.initial_components is not None:
            return min(self.initial_components, design.shape[0])
        return design.shape[0]

    def _design(self, X, rng):
        indices = rng.choice(
            X.shape[0], size=min(self.n_design_points, X.shape[0]), replace=False
        )
        self.design_indices_ = indices.copy()
        return X[indices].copy()

    def _bandwidth(self, X, design):
        target = self.target_neighbor_count
        leave_out_indices = self.design_indices_ if self.leave_one_out else None
        if target is None:
            if self.leave_one_out:
                target = self.target_neighbor_fraction * (X.shape[0] - 1)
            else:
                target = max(
                    1.0,
                    min(float(X.shape[0] - 1), self.target_neighbor_fraction * X.shape[0]),
                )
        # A common origin prevents cancellation in the kernel count's squared distances.
        origin = X[0]
        return float(
            select_s_values_by_average_kernel_count(
                X - origin,
                1,
                target_neighbor_counts=[target],
                test_centers=design - origin,
                max_bisection_steps=50,
                leave_out_indices=leave_out_indices,
            )[0]
        )

    def _moment_design(self, X, design, s, leave_out_indices=None):
        """Return the prototype's localized zeroth and vector first moments."""
        zeroth = np.zeros(design.shape[0], dtype=float)
        first = np.zeros_like(design, dtype=float)
        s2 = s * s
        denominator = X.shape[0] - int(leave_out_indices is not None)
        for c0 in range(0, design.shape[0], self.design_batch_size):
            c1 = min(c0 + self.design_batch_size, design.shape[0])
            centers = design[c0:c1]
            c0_sum = np.zeros(c1 - c0, dtype=float)
            c1_sum = np.zeros_like(centers)
            for x0 in range(0, X.shape[0], self.data_batch_size):
                points = X[x0 : x0 + self.data_batch_size]
                difference = points[:, None, :] - centers[None, :, :]
                kernel = np.exp(-0.5 * np.sum(difference * difference, axis=2) / s2)
                c0_sum += np.sum(kernel, axis=0)
                c1_sum += np.sum(difference * kernel[:, :, None], axis=0)
            if leave_out_indices is not None:
                difference = X[leave_out_indices[c0:c1]] - centers
                kernel = np.exp(-0.5 * np.sum(difference * difference, axis=1) / s2)
                c0_sum -= kernel
                c1_sum -= difference * kernel[:, None]
            zeroth[c0:c1] = c0_sum / denominator
            first[c0:c1] = c1_sum / denominator
        return zeroth, first

    @staticmethod
    def _kernel_matrix(design, means, variances, s):
        difference = means[None, :, :] - design[:, None, :]
        return np.exp(
            -0.5
            * np.sum(difference * difference, axis=2)
            / (variances[None, :] + s * s)
        )

    def _solve_weights(self, matrix, target, weights, penalty):
        n_rows = matrix.shape[0]
        frobenius = float(np.sum(matrix * matrix))
        step = 0.75 / max(1e-8, 2.0 * frobenius / n_rows)
        candidate = weights.copy()

        def objective(values):
            residual = matrix @ values - target
            safe_values = values + 1e-12
            return float(
                np.dot(residual, residual) / n_rows
                - penalty / n_rows * np.sum(safe_values * np.log(safe_values))
            )

        current_objective = objective(candidate)
        for _ in range(self.weight_steps):
            residual = matrix @ candidate - target
            gradient = 2.0 * (matrix.T @ residual) / n_rows
            gradient -= penalty / n_rows * (np.log(candidate + 1e-12) + 1.0)
            local_step = step
            for _ in range(40):
                proposed = self._project_simplex(candidate - local_step * gradient)
                proposed_objective = objective(proposed)
                if proposed_objective <= current_objective:
                    break
                local_step *= 0.5
            else:
                break
            if np.max(np.abs(proposed - candidate)) <= 1e-12:
                break
            candidate = proposed
            current_objective = proposed_objective
            step = local_step * 1.05
        return candidate

    def _prune(self, means, variances, weights):
        keep = np.flatnonzero(weights > self.active_weight_tol)
        if keep.size == 0:
            keep = np.argsort(-weights)[:1]
        weights = weights[keep]
        weights /= np.sum(weights)
        return means[keep], variances[keep], weights, keep

    @staticmethod
    def _solve_mean_system(A, target, design, means_reference):
        K = A.shape[1]
        row_sum = np.sum(A, axis=1)
        rhs = A.T @ (target + row_sum[:, None] * design)
        ata = A.T @ A
        ridge = 2e-2 * (np.trace(ata) / max(K, 1) + 1.0)
        return np.linalg.solve(
            ata + ridge * np.eye(K), rhs + ridge * means_reference
        )

    def _homogeneous_internal_step(self, design, C, Z, s, means, weights):
        variances = np.full(len(weights), self.base_variance, dtype=float)
        W = self._kernel_matrix(design, means, variances, s)
        # Section 2.5.2 fits nu from the observed zeroth moments with the
        # current means and weights, rather than substituting the ambient d.
        nu = float(np.dot(C, W @ weights) / np.dot(C, C))
        weights = self._solve_weights(W, nu * C, weights, self.regularization)
        means, variances, weights, _ = self._prune(means, variances, weights)
        A = (
            self._kernel_matrix(design, means, variances, s)
            * weights[None, :]
            * (s * s / (self.base_variance + s * s))
        )
        means = self._solve_mean_system(A, nu * Z, design, means)
        return means, weights, nu

    def _inhomogeneous_internal_step(
        self, design, C, Z, s, means, variances, weights, effective_dimension
    ):
        W = self._kernel_matrix(design, means, variances, s)
        alpha = np.power(1.0 + variances / (s * s), -0.5 * effective_dimension)
        gamma = alpha / (1.0 + variances / (s * s))
        nu = np.power(
            1.0 + self.base_variance / (s * s), effective_dimension / 2.0
        )
        B = W * alpha[None, :]
        weights = self._solve_weights(B, C, weights, self.regularization / (nu * nu))
        means, variances, weights, keep = self._prune(means, variances, weights)
        A = (
            self._kernel_matrix(design, means, variances, s)
            * weights[None, :]
            * gamma[keep][None, :]
        )
        means = self._solve_mean_system(A, Z, design, means)
        return (
            means,
            variances,
            weights,
            float(nu),
            float(self.regularization / (nu * nu)),
        )

    def _adaptive_labeling(
        self, X, means, variances, weights, effective_dimension, directions=None
    ):
        if self.mode == "inhomogeneous":
            variances = np.clip(variances, self.min_variance, self.max_variance)
        difference = X[:, None, :] - means[None, :, :]
        log_probability = np.log(np.maximum(weights, 1e-300))[None, :] - 0.5 * (
            effective_dimension * np.log(variances)[None, :]
            + np.sum(difference * difference, axis=2) / variances[None, :]
        )
        log_probability -= np.max(log_probability, axis=1, keepdims=True)
        responsibilities = np.exp(log_probability)
        responsibilities /= np.maximum(
            np.sum(responsibilities, axis=1, keepdims=True), 1e-300
        )
        nk = np.sum(responsibilities, axis=0)
        means = (responsibilities.T @ X) / np.maximum(nk[:, None], 1e-12)
        weights = nk / np.sum(nk)
        if self.mode == "homogeneous":
            return means, variances, weights

        projected = np.einsum(
            "nkd,ld->nkl", X[:, None, :] - means[None, :, :], directions
        )
        variances = np.sum(
            responsibilities[:, :, None] * projected * projected, axis=(0, 2)
        ) / np.maximum(nk * directions.shape[0], 1e-12)
        return (
            means,
            np.clip(variances, self.min_variance, self.max_variance),
            weights,
        )

    def _effective_dimension(self, design, C, means, variances, weights, s):
        ambient_dimension = float(design.shape[1])
        lower = min(2.0, ambient_dimension) if self.cap_effective_dimension else 2.0
        upper = (
            ambient_dimension if self.cap_effective_dimension
            else max(20.0, float(np.ceil(1.5 * ambient_dimension)))
        )
        coarse_step = max(0.5, design.shape[1] / 40.0)
        log_factors = np.log1p(variances / (s * s))
        kernel = self._kernel_matrix(design, means, variances, s)

        def loss(candidate):
            fitted = kernel @ (weights * np.exp(-0.5 * candidate * log_factors))
            return float(np.sum((fitted - C) ** 2))

        coarse = np.arange(lower, upper + 1e-12, coarse_step)
        if self.cap_effective_dimension and coarse[-1] < upper:
            coarse = np.append(coarse, upper)
        best = float(coarse[np.argmin([loss(value) for value in coarse])])
        fine_step = coarse_step / 5.0
        fine_upper = min(upper, best + coarse_step)
        fine = np.arange(max(lower, best - coarse_step), fine_upper + 1e-12, fine_step)
        if self.cap_effective_dimension and fine[-1] < fine_upper:
            fine = np.append(fine, fine_upper)
        estimate = float(fine[np.argmin([loss(value) for value in fine])])
        return float(np.clip(estimate, lower, upper)) if self.cap_effective_dimension else estimate

    @staticmethod
    def _negative_log_likelihood(X, means, variances, weights):
        d = X.shape[1]
        difference = X[:, None, :] - means[None, :, :]
        log_density = np.log(np.maximum(weights, 1e-300))[None, :] - 0.5 * (
            d * np.log(2.0 * np.pi * variances)[None, :]
            + np.sum(difference * difference, axis=2) / variances[None, :]
        )
        maximum = np.max(log_density, axis=1, keepdims=True)
        return float(
            -np.mean(
                maximum[:, 0] + np.log(np.sum(np.exp(log_density - maximum), axis=1))
            )
        )

    def _diagnostics(
        self,
        X,
        design,
        C,
        Z,
        s,
        means,
        variances,
        weights,
        effective_dimension,
        nu=1.0,
        homogeneous_moments=False,
    ):
        kernel = self._kernel_matrix(design, means, variances, s)
        if homogeneous_moments:
            # Equations (2.2)--(2.3): the reported residuals must retain the
            # normalizing factor nu used by the homogeneous updates.
            zero_residual = kernel @ weights - nu * C
            A = kernel * weights[None, :] * (
                s * s / (self.base_variance + s * s)
            )
            first_residual = A @ means - (
                nu * Z + np.sum(A, axis=1)[:, None] * design
            )
            zero_loss = float(np.mean(zero_residual * zero_residual))
            first_loss = float(np.mean(first_residual * first_residual))
            return (
                zero_loss,
                first_loss,
                self._negative_log_likelihood(X, means, variances, weights),
            )
        alpha = np.power(1.0 + variances / (s * s), -0.5 * effective_dimension)
        gamma = alpha / (1.0 + variances / (s * s))
        zero_residual = kernel @ (weights * alpha) - C
        A = kernel * weights[None, :] * gamma[None, :]
        first_residual = A @ means - (Z + np.sum(A, axis=1)[:, None] * design)
        zero_loss = float(np.mean(zero_residual * zero_residual))
        first_loss = float(np.mean(first_residual * first_residual))
        return (
            zero_loss,
            first_loss,
            self._negative_log_likelihood(X, means, variances, weights),
        )

    def fit(self, X, iteration_callback=None, **dataset):
        X = np.asarray(X, dtype=float)
        if (
            X.ndim != 2
            or X.shape[0] < 2
            or X.shape[1] == 0
            or not np.all(np.isfinite(X))
        ):
            raise ValueError(
                "X must be a finite two-dimensional array with at least two observations and one feature"
            )
        if np.all(X == X[0]):
            raise ValueError("Automatic bandwidth selection requires nonconstant observations")
        rng = np.random.default_rng(self.random_state)
        design = self._design(X, rng)
        self.s_ = self._bandwidth(X, design)
        self.design_points_ = design.copy()
        leave_out_indices = self.design_indices_ if self.leave_one_out else None
        self.observed_zeroth_moments_, self.observed_moments_ = self._moment_design(
            X, design, self.s_, leave_out_indices=leave_out_indices
        )
        initial_count = self._initial_component_count(design)
        means = (
            design.copy()
            if initial_count == len(design)
            else self._farthest_seeds(design, initial_count, rng)
        )
        variances = np.full(initial_count, self.base_variance, dtype=float)
        weights = np.full(initial_count, 1.0 / initial_count)
        initial_kernel = self._kernel_matrix(design, means, variances, self.s_)
        homogeneous_nu = float(
            np.dot(self.observed_zeroth_moments_, initial_kernel @ weights)
            / np.dot(self.observed_zeroth_moments_, self.observed_zeroth_moments_)
        )
        self.history_ = []
        self.objective_history_ = []
        self.moment_objective_history_ = []
        self.entropy_penalty_history_ = []
        self.weight_objective_history_ = []
        self.negative_log_likelihood_history_ = []
        self.converged_ = False
        previous_block_loss = None
        stable_blocks = 0

        def report(
            iteration,
            phase,
            *,
            effective_dimension,
            nu=None,
            penalty=None,
            external=0,
            internal=0,
            homogeneous_moments=False,
        ):
            zero_loss, first_loss, nll = self._diagnostics(
                X,
                design,
                self.observed_zeroth_moments_,
                self.observed_moments_,
                self.s_,
                means,
                variances,
                weights,
                effective_dimension,
                1.0 if nu is None else nu,
                homogeneous_moments,
            )
            moment_loss = zero_loss + first_loss
            strength = (
                self.regularization
                if homogeneous_moments
                else self.regularization / ((1.0 if nu is None else nu) ** 2)
            )
            # This smoothed entropy has exactly the derivative used by
            # _solve_weights, including at zero simplex weights.
            safe_weights = weights + 1e-12
            entropy_penalty = -strength / len(design) * float(
                np.sum(safe_weights * np.log(safe_weights))
            )
            weight_objective = zero_loss + entropy_penalty
            loss = moment_loss + entropy_penalty
            snapshot = IterationSnapshot(
                iteration=iteration,
                loss=loss,
                parameters=MixtureParameters.spherical(
                    means, weights, np.sqrt(variances)
                ),
                phase=phase,
                losses={
                    "zeroth_moment": zero_loss,
                    "first_moment": first_loss,
                    "moment_objective": moment_loss,
                    "entropy_penalty": entropy_penalty,
                    "weight_objective": weight_objective,
                    "negative_log_likelihood": nll,
                },
                metadata={
                    "bandwidth": self.s_,
                    "mode": self.mode,
                    "n_components": len(means),
                    "effective_dimension": effective_dimension,
                    "nu": nu,
                    "penalty": penalty,
                    "external_step": external,
                    "internal_step": internal,
                },
            )
            self.history_.append(snapshot)
            self.objective_history_.append(loss)
            self.moment_objective_history_.append(moment_loss)
            self.entropy_penalty_history_.append(entropy_penalty)
            self.weight_objective_history_.append(weight_objective)
            self.negative_log_likelihood_history_.append(nll)
            if iteration_callback is not None:
                iteration_callback(snapshot)

        def check_convergence():
            nonlocal previous_block_loss, stable_blocks
            if self.objective_rtol == 0 and self.objective_atol == 0:
                return False
            current_loss = self.objective_history_[-1]
            if previous_block_loss is not None:
                tolerance = self.objective_atol + self.objective_rtol * abs(
                    previous_block_loss
                )
                if abs(current_loss - previous_block_loss) <= tolerance:
                    stable_blocks += 1
                else:
                    stable_blocks = 0
            previous_block_loss = current_loss
            self.converged_ = stable_blocks >= self.convergence_patience
            return self.converged_

        iteration = 0
        report(
            iteration,
            "initialization",
            effective_dimension=float(X.shape[1]),
            nu=homogeneous_nu,
            homogeneous_moments=True,
        )

        effective_dimension = float(X.shape[1])
        if self.mode == "homogeneous":
            for external in range(1, self.max_steps + 1):
                for internal in range(1, self.internal_steps + 1):
                    means, weights, nu = self._homogeneous_internal_step(
                        design,
                        self.observed_zeroth_moments_,
                        self.observed_moments_,
                        self.s_,
                        means,
                        weights,
                    )
                    variances = np.full(len(weights), self.base_variance)
                    iteration += 1
                    report(
                        iteration,
                        "optimization",
                        effective_dimension=float(X.shape[1]),
                        nu=nu,
                        penalty=self.regularization,
                        external=external,
                        internal=internal,
                        homogeneous_moments=True,
                    )
                means, variances, weights = self._adaptive_labeling(
                    X, means, variances, weights, X.shape[1]
                )
                iteration += 1
                report(
                    iteration,
                    "labeling",
                    effective_dimension=float(X.shape[1]),
                    nu=nu,
                    external=external,
                    internal=self.internal_steps,
                    homogeneous_moments=True,
                )
                if check_convergence():
                    break
        elif self.max_steps > 0:
            # The prototype intentionally starts Section 3 with one complete
            # Section 2.5 block before estimating heterogeneous variances.
            for internal in range(1, self.internal_steps + 1):
                means, weights, nu = self._homogeneous_internal_step(
                    design,
                    self.observed_zeroth_moments_,
                    self.observed_moments_,
                    self.s_,
                    means,
                    weights,
                )
                variances = np.full(len(weights), self.base_variance)
                iteration += 1
                report(
                    iteration,
                    "warmup",
                    effective_dimension=float(X.shape[1]),
                    nu=nu,
                    penalty=self.regularization,
                    external=1,
                    internal=internal,
                    homogeneous_moments=True,
                )
            directions = rng.normal(
                size=(min(self.n_directions, X.shape[1]), X.shape[1])
            )
            directions /= np.maximum(
                np.linalg.norm(directions, axis=1, keepdims=True), np.finfo(float).tiny
            )
            means, variances, weights = self._adaptive_labeling(
                X, means, variances, weights, X.shape[1], directions
            )
            effective_dimension = self._effective_dimension(
                design,
                self.observed_zeroth_moments_,
                means,
                variances,
                weights,
                self.s_,
            )
            iteration += 1
            report(
                iteration,
                "labeling",
                effective_dimension=effective_dimension,
                nu=np.power(
                    1.0 + self.base_variance / (self.s_ * self.s_),
                    effective_dimension / 2.0,
                ),
                external=1,
                internal=self.internal_steps,
            )
            check_convergence()
            for external in range(2, self.max_steps + 1):
                for internal in range(1, self.internal_steps + 1):
                    means, variances, weights, nu, penalty = (
                        self._inhomogeneous_internal_step(
                            design,
                            self.observed_zeroth_moments_,
                            self.observed_moments_,
                            self.s_,
                            means,
                            variances,
                            weights,
                            effective_dimension,
                        )
                    )
                    iteration += 1
                    report(
                        iteration,
                        "optimization",
                        effective_dimension=effective_dimension,
                        nu=nu,
                        penalty=penalty,
                        external=external,
                        internal=internal,
                    )
                means, variances, weights = self._adaptive_labeling(
                    X, means, variances, weights, effective_dimension, directions
                )
                effective_dimension = self._effective_dimension(
                    design,
                    self.observed_zeroth_moments_,
                    means,
                    variances,
                    weights,
                    self.s_,
                )
                iteration += 1
                report(
                    iteration,
                    "labeling",
                    effective_dimension=effective_dimension,
                    nu=np.power(
                        1.0 + self.base_variance / (self.s_ * self.s_),
                        effective_dimension / 2.0,
                    ),
                    external=external,
                    internal=self.internal_steps,
                )
                if check_convergence():
                    break

        self.means_ = np.asarray(means, dtype=float)
        self.sigmas_ = np.sqrt(np.asarray(variances, dtype=float))
        self.weights_ = np.asarray(weights, dtype=float)
        self.weights_ /= np.sum(self.weights_)
        self.effective_dimension_ = float(
            effective_dimension if self.mode == "inhomogeneous" else X.shape[1]
        )
        self.amplitudes_ = self.weights_ * np.exp(
            -0.5
            * self.effective_dimension_
            * np.log1p(variances / (self.s_ * self.s_))
        )
        self.objective_ = float(self.objective_history_[-1])
        self.moment_objective_ = float(self.moment_objective_history_[-1])
        self.entropy_penalty_ = float(self.entropy_penalty_history_[-1])
        self.weight_objective_ = float(self.weight_objective_history_[-1])
        self.negative_log_likelihood_ = float(self.negative_log_likelihood_history_[-1])
        self.n_iter_ = iteration
        return self

    def params_dict(self):
        if not hasattr(self, "means_"):
            raise RuntimeError("fit must be called before params_dict")
        return {
            "means": self.means_.copy(),
            "weights": self.weights_.copy(),
            "covariances": np.square(self.sigmas_)[:, None, None]
            * np.eye(self.means_.shape[1])[None, :, :],
        }


__all__ = ["SmoothEMGaussianMixtureModel"]
