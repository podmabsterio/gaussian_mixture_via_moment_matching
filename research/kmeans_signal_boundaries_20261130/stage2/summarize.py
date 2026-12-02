"""Validate stage-2 runs and summarize recovery and paired errors."""

import argparse
import csv
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

# isort: split
from run import METHODS, THRESHOLD, Case, model, read_json, seed

# isort: split
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from threadpoolctl import threadpool_limits

GROUPS = ("all", "bad_kmeans")


def separate_score(truth, estimated):
    if len(estimated) < 3:
        return None
    pairs = [(sum(distances), max(distances)) for order in permutations(estimated, 3)
             for distances in ([float(np.dot(x - y, x - y)) for x, y in zip(truth, order, strict=True)],)]
    separation = min(np.linalg.norm(x - y) for x, y in combinations(truth, 2))
    return np.sqrt(min(pairs, key=lambda pair: pair[0])[1]) / separation


def checked_params(raw):
    means, vars_, weights = map(np.asarray, raw)
    assert len(means) == len(vars_) == len(weights)
    assert np.isfinite(means).all() and np.all(np.isfinite(vars_) & (vars_ > 0))
    assert np.all(np.isfinite(weights) & (weights > 0))
    np.testing.assert_allclose(weights.sum(), 1., rtol=0, atol=1e-12)
    return means, vars_, weights


def independent_density(points, means, variances, weights):
    logs = [multivariate_normal.logpdf(points, mean=mu, cov=np.repeat(v, points.shape[1])) + np.log(w)
            for mu, v, w in zip(means, variances, weights, strict=True)]
    return logsumexp(logs, axis=0)


def verify(rows, plan):
    wanted = {(name, repeat) for name in plan["cases"] for repeat in range(plan["repeats"])}
    assert len(rows) == len(wanted) and {(r["condition"], r["repeat"]) for r in rows} == wanted
    for row in rows:
        assert tuple(row["fits"]) == METHODS
        assert row["fit_seed"] == seed(plan["fit_seed"], row["repeat"])
        plane, weights, scales, _ = model(Case(*plan["cases"][row["condition"]]))
        truth = np.pad(plane, ((0, 0), (0, plan["d"] - 2)))
        for params in row["starts"].values():
            if params is None:
                continue
            fitted, _, _ = checked_params(params["params"])
            np.testing.assert_allclose(separate_score(truth, fitted), params["max_error"], atol=1e-12)
        mom1, mom2 = (row["fits"][method] for method in ("mom_km", "mom_oracle"))
        if mom1["publishable"] and mom2["publishable"]:
            assert mom1["probe_indices"] == mom2["probe_indices"]
            assert len(mom1["probe_indices"]) == plan["moment"]["n_test_centers"]
            assert mom1["bandwidth"] == mom2["bandwidth"]
            np.testing.assert_allclose(mom1["bandwidth"], 0.8 * np.median(np.sqrt(row["starts"]["km"]["params"][1])))
        audit_kl = row["repeat"] in (0, plan["repeats"] // 2, plan["repeats"] - 1)
        if audit_kl:
            rng = np.random.default_rng(np.random.SeedSequence([plan["test_seed"], row["repeat"]]))
            u = rng.random(plan["n_test"])
            z = rng.standard_normal((plan["n_test"], plan["d"]))
            labels = np.searchsorted(np.cumsum(weights)[:-1], u)
            points = truth[labels] + scales[labels, None] * z

            truth_logpdf = independent_density(points, truth, scales**2, weights)
        for method, estimate in row["fits"].items():
            if not estimate["publishable"]:
                assert not estimate["recovered"] and estimate["forward_kl"] is None and estimate["failure"]
                continue
            means, variance, mix = checked_params(estimate["params"])
            assert len(means) == estimate["k"] and np.isfinite(estimate["forward_kl"])
            computed = separate_score(truth, means)
            if computed is None:
                assert estimate["max_error"] is None and not estimate["recovered"]
            else:
                np.testing.assert_allclose(computed, estimate["max_error"], atol=1e-12)
                assert bool(computed <= THRESHOLD) == estimate["recovered"]
            if method == "smooth":
                assert np.all(mix > plan["smooth"]["active_weight_tol"])
            if audit_kl:
                reference = float(np.mean(truth_logpdf - independent_density(points, means, variance, mix)))
                np.testing.assert_allclose(reference, estimate["forward_kl"], atol=1e-10)
    print(f"Verified {len(rows)} datasets, {len(rows)*len(METHODS)} fit records, and independently checked KL.")


def bootstrap_mean(values):
    if len(values) == 0:
        return None, None, None
    a = np.asarray(values)
    rng = np.random.default_rng(2611305400)
    boot = rng.choice(a, size=(20000, len(a)), replace=True).mean(axis=1)
    return float(a.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()


def aggregate(rows, plan):
    summary, contrasts = [], []
    smooth_uses_stopping_test = any(
        plan["smooth"].get(tolerance, 0) > 0
        for tolerance in ("objective_rtol", "objective_atol")
    )
    for condition in plan["cases"]:
        group = [r for r in rows if r["condition"] == condition]
        bad = [r for r in group if r["starts"]["km"]["max_error"] > THRESHOLD]
        for subset_name, subset in zip(GROUPS, (group, bad), strict=True):
            base = {"condition": condition, "group": subset_name, "n": len(subset), "total_bad_kmeans": len(bad)}
            for method in METHODS:
                fits = [r["fits"][method] for r in subset]
                valid = [fit for fit in fits if fit["publishable"]]
                errors = [fit["max_error"] for fit in valid if fit["max_error"] is not None]
                kl = [fit["forward_kl"] for fit in valid]
                components = Counter(fit["k"] for fit in valid)
                uses_stopping_test = method.startswith("em_") or (
                    method == "smooth" and smooth_uses_stopping_test
                )
                summary.append(dict(base, method=method, recovered=sum(fit["recovered"] for fit in fits),
                                    finite=len(valid), failed=len(fits)-len(valid),
                                    nonconverged=sum(fit.get("converged") is False for fit in valid)
                                    if uses_stopping_test else None,
                                    mean_kl=float(np.mean(kl)) if kl else None,
                                    median_error=float(np.median(errors)) if errors else None, error_n=len(errors),
                                    k_histogram=" ".join(f"{k}:{v}" for k, v in sorted(components.items())),
                                    k_extra=sum(n for k, n in components.items() if k > 3),
                                    k_missing=sum(n for k, n in components.items() if k < 3)))
            for left, right in combinations(METHODS, 2):
                wins = sum(r["fits"][right]["recovered"] and not r["fits"][left]["recovered"]
                           for r in subset)
                losses = sum(r["fits"][left]["recovered"] and not r["fits"][right]["recovered"]
                             for r in subset)
                contrasts.append(dict(base, target=right, reference=left, metric="recovered",
                                      paired_n=len(subset), mean_difference=(wins - losses) / len(subset)
                                      if subset else None, ci_low=None, ci_high=None,
                                      target_only=wins, reference_only=losses))
                for metric in ("forward_kl", "max_error"):
                    diffs = [r["fits"][right][metric] - r["fits"][left][metric] for r in subset
                             if all(r["fits"][m][metric] is not None for m in (left, right))]
                    mean, low, high = bootstrap_mean(diffs)
                    contrasts.append(dict(base, target=right, reference=left, metric=metric, paired_n=len(diffs),
                                          mean_difference=mean, ci_low=low, ci_high=high,
                                          target_only=None, reference_only=None))
    return summary, contrasts


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = read_json(args.output / "run.json")["plan"]
    rows = read_json(args.output / "samples.json")
    with threadpool_limits(limits=1):
        verify(rows, plan)
        summary, contrasts = aggregate(rows, plan)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "contrasts.csv", contrasts)
    print(f"Wrote {len(summary)} summary rows and {len(contrasts)} paired contrasts.")


if __name__ == "__main__":
    main()
