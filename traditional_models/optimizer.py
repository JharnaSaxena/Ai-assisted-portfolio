"""
Reusable constrained mean-variance optimizer for Teams C and E.

Objective:
    maximize mu.T @ w - lambda * (w.T @ covariance @ w)

Constraints:
    sum(w) = 1
    0 <= w_i <= max_weight

All return inputs must be in DECIMAL units:
    0.01 = 1% weekly return.
The covariance matrix must be calculated from returns in the same units
and its rows/columns must use the same asset order as expected_returns.
"""
import numpy as np
from scipy.optimize import minimize


def optimize_portfolio(
    expected_returns,
    covariance,
    risk_aversion=5.0,
    max_weight=0.30,
):
    """Optimize portfolio weights and return weights plus diagnostics."""
    mu = np.asarray(expected_returns, dtype=float).reshape(-1)
    cov = np.asarray(covariance, dtype=float)

    n_assets = mu.size
    if n_assets == 0:
        raise ValueError("expected_returns must contain at least one asset.")
    if cov.shape != (n_assets, n_assets):
        raise ValueError(
            f"covariance must have shape {(n_assets, n_assets)}, got {cov.shape}."
        )
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("Inputs contain NaN or infinite values.")
    if risk_aversion < 0:
        raise ValueError("risk_aversion must be non-negative.")
    if not (0 < max_weight <= 1):
        raise ValueError("max_weight must be greater than 0 and at most 1.")
    if n_assets * max_weight < 1.0 - 1e-12:
        raise ValueError(
            "Infeasible constraints: n_assets * max_weight must be at least 1."
        )

    # Covariance should be symmetric; remove tiny floating-point asymmetry.
    cov = (cov + cov.T) / 2.0

    # Reject materially non-PSD covariance matrices. Tiny negative eigenvalues
    # can occur from numerical rounding, so tolerate a small numerical margin.
    min_eigenvalue = float(np.linalg.eigvalsh(cov).min())
    if min_eigenvalue < -1e-8:
        raise ValueError(
            "Covariance matrix is not positive semi-definite. "
            "Check data alignment or use a documented covariance estimator."
        )

    x0 = np.full(n_assets, 1.0 / n_assets, dtype=float)

    def objective(weights):
        expected_portfolio_return = float(mu @ weights)
        portfolio_variance = float(weights @ cov @ weights)
        return -(expected_portfolio_return - risk_aversion * portfolio_variance)

    def gradient(weights):
        # Exact gradient of the objective; much faster than finite differences.
        return -(mu - 2.0 * risk_aversion * (cov @ weights))

    constraints = [
        {"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0),
         "jac": lambda weights: np.ones_like(weights)}
    ]
    bounds = [(0.0, float(max_weight))] * n_assets

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        jac=gradient,
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 2000, "ftol": 1e-12},
    )

    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    weights = np.asarray(result.x, dtype=float)
    # Only correct tiny numerical drift; do not silently clip a materially
    # infeasible solution.
    if np.min(weights) < -1e-7 or np.max(weights) > max_weight + 1e-7:
        raise RuntimeError("Optimizer returned weights outside the constraints.")
    weights[np.abs(weights) < 1e-10] = 0.0
    weights = weights / weights.sum()

    variance = float(weights @ cov @ weights)
    if variance < -1e-10:
        raise RuntimeError("Calculated portfolio variance is negative.")

    return {
        "weights": weights,
        "expected_return": float(mu @ weights),
        "variance": max(variance, 0.0),
        "volatility": float(np.sqrt(max(variance, 0.0))),
        "objective_value": float(mu @ weights - risk_aversion * variance),
        "risk_aversion": float(risk_aversion),
        "max_weight": float(max_weight),
        "success": bool(result.success),
        "message": str(result.message),
    }
