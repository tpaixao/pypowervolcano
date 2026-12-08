"""Core power computations for two-sided effect-scale tests.

The module is deliberately model-agnostic: the only inputs are the
effect estimate (theta), its standard error (SE), and the residual
degrees of freedom (df). ``df=None`` selects the asymptotic normal (z)
approximation; a finite ``df`` selects the noncentral t family, which
is exact for t-distributed test statistics and recovers the z case as
df grows.

All power values are plug-in: they are conditional on the observed SE,
i.e. they answer "if the true effect equals the observed estimate and
the SE is as observed, what is the probability of rejecting". This is
a prediction, not a posterior statement, and is inherited deliberately
from the volcanoPower design.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, special, stats

from ._common import check_alpha, check_target_power, prepare
from .inversion import pvalue as _pvalue

__all__ = [
    "power",
    "power_bounds",
    "power_se_bounds",
    "power_se_marginal",
    "mde",
    "mde_bounds",
    "p_at_power",
    "power_table",
]

# Above this df the SE is effectively known; the plug-in power is the
# expected power to well below 1e-3, so power_se_marginal returns it
# directly (also avoids Gamma/weight overflow at very large df).
_SE_MARGINAL_PLUGIN_DF = 300.0


def power(estimate, se, df=None, alpha=0.05):
    """Two-sided plug-in power at the observed effect size.

    Parameters
    ----------
    estimate : array_like
        Effect estimate (log fold change, log hazard ratio, ...), any
        additive scale.
    se : array_like
        Standard error of the estimate, same units.
    df : float, array_like or None
        Residual degrees of freedom. ``None`` means the test is
        asymptotic (z); a finite value uses the noncentral t family.
    alpha : float
        Two-sided significance level.

    Returns
    -------
    ndarray
        ``power = P(|T| > t_{1 - alpha/2, df})`` for
        ``T ~ noncentral t(df, ncp = estimate / se)``; the normal
        limit when ``df`` is None.
    """
    check_alpha(alpha)
    estimate, se, df_arr = prepare(estimate, se, df)
    ncp = estimate / se
    if df_arr is None:
        crit = stats.norm.ppf(1.0 - alpha / 2.0)
        pw = stats.norm.sf(crit - ncp) + stats.norm.cdf(-crit - ncp)
        # exact size at the boundary (the two-tail sum is 1 ulp off)
        return np.where(ncp == 0.0, alpha, pw)
    # Two-sided t power via the noncentral F: |T| > t* <=> T^2 > t*^2 and
    # T^2 ~ F(1, df, ncp^2). scipy's nct is numerically unreliable for
    # |ncp| beyond ~8 (NaNs); ncf.sf matches quadrature to ~1e-14 across
    # the whole range, but is broken exactly at nc = 0, where the answer
    # is alpha by construction of the critical value.
    crit = stats.t.ppf(1.0 - alpha / 2.0, df_arr)
    ncp2 = ncp ** 2
    pw = stats.ncf.sf(crit ** 2, 1, df_arr, ncp2)
    pw = np.where(ncp2 == 0.0, alpha, pw)
    return np.clip(pw, 0.0, 1.0)


def power_bounds(estimate, se, alpha=0.05, df_low=2.0, df_high=None):
    """Power interval when the residual df is genuinely unknown.

    Returns ``(power_low, power_high)``: plug-in power evaluated at
    ``df_low`` (conservative, heavy tails) and at ``df_high`` (``None``
    means infinity, the z limit). The true power for any unknown
    ``df`` in ``[df_low, df_high]`` lies inside the interval, so the
    width of the interval is exactly what the unknown df costs you.

    This matters most at small df: at alpha = 0.05 the critical value
    is 4.30 at df = 2 versus 1.96 under z, so an effect/SE ratio that
    looks comfortably detectable under z may be undetectable under t;
    z-based power materially overstates detectability exactly for the
    small-n designs people worry about (3 vs 3, residual df 4).
    """
    power_low = power(estimate, se, df=df_low, alpha=alpha)
    if df_high is None:
        power_high = power(estimate, se, df=None, alpha=alpha)
    else:
        power_high = power(estimate, se, df=df_high, alpha=alpha)
    return power_low, power_high


def power_se_bounds(estimate, se, df=None, alpha=0.05, confidence=0.95):
    """Power interval from uncertainty in the standard error estimate.

    Plug-in power conditions on the observed SE as if it were exact.
    When the SE is itself estimated from data with ``df`` residual
    degrees of freedom, ``df * se^2 / sigma^2 ~ chi2(df)``, so the true
    SE ``sigma`` is uncertain. This returns the power interval implied
    by a ``confidence``-level interval for sigma: power decreases in
    sigma (at fixed effect), so the lower power bound uses the upper
    sigma bound and vice versa.

    With ``df=None`` the SE is treated as known (the z case), so both
    bounds equal the plug-in power (a zero-width interval).

    This is the SE-uncertainty analog of :func:`power_bounds` (which
    brackets over unknown df). It removes the *SE-noise* component of
    the plug-in optimism, but not the effect-noise (winner's curse)
    component: the effect estimate is still plugged in as truth.

    Returns ``(power_low, power_high)``.
    """
    check_alpha(alpha)
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    estimate, se, df_arr = prepare(estimate, se, df)
    if df_arr is None:
        pw = power(estimate, se, df=None, alpha=alpha)
        return pw, pw.copy()
    tail = (1.0 - float(confidence)) / 2.0
    chi_lo = stats.chi2.ppf(tail, df_arr)  # small quantile -> large sigma
    chi_hi = stats.chi2.ppf(1.0 - tail, df_arr)  # large quantile -> small sigma
    sigma_low = se * np.sqrt(df_arr / chi_hi)
    sigma_high = se * np.sqrt(df_arr / chi_lo)
    power_high = power(estimate, sigma_low, df=df_arr, alpha=alpha)
    power_low = power(estimate, sigma_high, df=df_arr, alpha=alpha)
    return power_low, power_high


def power_se_marginal(estimate, se, df=None, alpha=0.05, n_nodes=48):
    """Power averaged over the sampling distribution of the SE.

    Rather than conditioning on the observed SE (plug-in) or taking a
    confidence bound, this integrates power over the true sigma implied
    by the observed SE: ``sigma = se * sqrt(df / W)`` with
    ``W ~ chi2(df)``. Conditioning on a downward-fluctuated SE inflates
    the noncentrality and hence the plug-in power; integrating over the
    full chi-square weight removes that convexity bias and yields the
    expected power given the observed SE.

    With ``df=None`` the SE is known, and this equals the plug-in power.
    For ``df >= 300`` the SE is essentially known as well (the
    correction is below ~1e-3), so the plug-in power is returned.

    The expectation is evaluated with Gauss-Laguerre quadrature matched
    to the chi-square kernel (``W = 2X`` with ``X ~ Gamma(df/2, 1)``),
    vectorized across features sharing each df value, so it is fast and
    deterministic while staying accurate over the whole df range.
    """
    check_alpha(alpha)
    estimate, se, df_arr = prepare(estimate, se, df)
    if df_arr is None:
        return power(estimate, se, df=None, alpha=alpha)

    t = np.atleast_1d(estimate).ravel() / np.atleast_1d(se).ravel()
    df_flat = df_arr.ravel()
    out = np.empty(t.shape, dtype=float)

    # large df: SE is known to high accuracy, plug-in is the limit
    large = df_flat >= _SE_MARGINAL_PLUGIN_DF
    if np.any(large):
        out[large] = power(t[large], 1.0, df=df_flat[large], alpha=alpha)

    # W = 2X, X ~ Gamma(df/2, 1): weight x^(df/2 - 1) e^-x, so a
    # generalized Gauss-Laguerre rule with lam = df/2 - 1 is exact for
    # polynomials and gives  sum_j w_j g(2 x_j) = Gamma(df/2) E[g(W)].
    for d in np.unique(df_flat[~large]):
        d = float(d)
        lam = d / 2.0 - 1.0
        x, w = special.roots_genlaguerre(n_nodes, lam)
        idx = df_flat == d
        # ncp = t * sqrt(W / df) = t * sqrt(2x / d); cap where power saturates
        ncp = np.clip(t[idx][:, None] * np.sqrt(2.0 * x[None, :] / d), -40.0, 40.0)
        pw = power(ncp, 1.0, df=d, alpha=alpha)
        out[idx] = np.sum(pw * w[None, :], axis=1) / special.gamma(d / 2.0)
    return out.reshape(np.shape(estimate))


def mde(se, df=None, alpha=0.05, target_power=0.8):
    """Minimum detectable effect: smallest ``|theta|`` with power >= target.

    Solves ``power(theta, se, df, alpha) = target_power`` exactly
    (brentq on the noncentrality). The familiar closed form
    ``theta = se * (z_{1 - alpha/2} + z_{power})`` is the large-df
    limit and ignores the opposite tail; this function is exact.
    """
    check_alpha(alpha)
    check_target_power(target_power, alpha)
    scalar_input = np.ndim(se) == 0
    se_arr = np.atleast_1d(np.asarray(se, dtype=float))
    if np.any(~np.isfinite(se_arr)) or np.any(se_arr <= 0):
        raise ValueError("se must be positive and finite")
    if df is None:
        df_arr = None
    else:
        df_arr = np.broadcast_arrays(np.asarray(df, dtype=float), se_arr)[0]
    out = np.empty(se_arr.shape, dtype=float)
    se_flat = se_arr.ravel()
    df_flat = None if df_arr is None else df_arr.ravel()
    for i, s in enumerate(se_flat):
        d = None if df_flat is None else float(df_flat[i])
        crit = stats.norm.ppf(1.0 - alpha / 2.0) if d is None else stats.t.ppf(1.0 - alpha / 2.0, d)

        def f(theta, s=s, d=d):
            return float(power(theta, s, df=d, alpha=alpha)) - target_power

        hi = s * (crit + 60.0)
        out.ravel()[i] = optimize.brentq(f, 0.0, hi, xtol=1e-12, rtol=1e-10)
    return float(out.ravel()[0]) if scalar_input else out


def mde_bounds(se, alpha=0.05, target_power=0.8, df_low=2.0, df_high=None):
    """MDE interval when df is unknown.

    Returns ``(mde_low, mde_high)`` where the lower bound is the
    optimistic z limit (``df_high=None``) and the upper bound is the
    conservative ``df_low`` MDE. If the observed effect is below
    ``mde_low``, it was undetectable even under the most favorable
    assumption; if it exceeds ``mde_high``, it was detectable under
    the least favorable one.
    """
    if df_high is None:
        mde_low = mde(se, df=None, alpha=alpha, target_power=target_power)
    else:
        mde_low = mde(se, df=df_high, alpha=alpha, target_power=target_power)
    mde_high = mde(se, df=df_low, alpha=alpha, target_power=target_power)
    return mde_low, mde_high


def p_at_power(target_power, df=None, alpha=0.05):
    """The raw p-value at which plug-in power equals ``target_power``.

    With fixed (df, alpha) the statistic ``|theta/se|`` is sufficient
    for power, so on a volcano plot (x = effect, y = -log10 p) the
    power frontier is a horizontal line at this p-value. This is the
    key structural fact that makes power-aware volcano annotation
    model-agnostic: no per-gene SE is needed to place the frontier,
    only (df, alpha, target).
    """
    check_alpha(alpha)
    check_target_power(target_power, alpha)
    d = None if df is None else float(df)
    crit = stats.norm.ppf(1.0 - alpha / 2.0) if d is None else stats.t.ppf(1.0 - alpha / 2.0, d)

    def f(k):
        return float(power(k, 1.0, df=d, alpha=alpha)) - target_power

    k = optimize.brentq(f, crit, crit + 60.0, xtol=1e-12, rtol=1e-10)
    if d is None:
        return float(2.0 * stats.norm.sf(k))
    return float(2.0 * stats.t.sf(k, d))


def power_table(estimate, se, pvalue=None, df=None, alpha=0.05, df_low=2.0):
    """Convenience per-feature table (dict of arrays).

    Keys: ``estimate``, ``se``, ``pvalue`` (computed under the z
    reference if not supplied), and either ``power`` (df known) or
    ``power_low`` / ``power_high`` (df unknown).
    """
    est, se_arr, df_arr = prepare(estimate, se, df)
    if pvalue is None:
        p = _pvalue(est, se_arr, df)
    else:
        p = np.broadcast_arrays(np.asarray(pvalue, dtype=float), est)[0]
    out = {"estimate": est, "se": se_arr, "pvalue": p}
    if df is None:
        lo, hi = power_bounds(est, se_arr, alpha=alpha, df_low=df_low)
        out["power_low"] = lo
        out["power_high"] = hi
    else:
        out["power"] = power(est, se_arr, df=df_arr, alpha=alpha)
    return out