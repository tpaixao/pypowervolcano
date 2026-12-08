#!/usr/bin/env python
"""Simulation benchmarks for pypowervolcano.

Each experiment targets a claim about the package that cannot be checked
with a closed form, and reports what the simulation actually shows:

1. ``plugin_power``      What does plug-in power mean operationally when the
                          effect AND the SE are noisy? (It is a prediction, not
                          a posterior; this quantifies the gap.)
2a. ``shrinkage``         Effect shrunk, SE not (apeglm-style pairing): both
                          routes (reported SE / inverted p) break, in opposite
                          directions, and the inversion "undoes" the shrinkage
                          silently.
2b. ``lrt_reference``     p-values referenced to chi-square (LRT) rather than
                          the t/z family: SE recovery is asymptotically exact
                          but statistic-dependent at small n.
2c. ``rank_test``         Rank-based p-values: no SE lives in them. The
                          recovered SE is noise.
3.  ``unknown_df``        power_bounds brackets the realized power for every
                          df in [2, inf), and the fixed-p-value frontier
                          ordering reverses the fixed-ncp ordering.
4.  ``roundtrip``         se_from_pvalue is exact at tiny df and tiny p.

Run with the project interpreter (not ``uv run``, which may re-sync
dependencies):  ``.venv/bin/python benchmarks/simulate.py [--quick]``

Results are written to ``benchmarks/results/`` (CSV + JSON + PNG). Sizes are
chosen so the full run takes well under a few minutes on a slow CPU; every
experiment is vectorized and uses a fixed seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pypowervolcano import p_at_power, power, power_bounds, power_se_bounds, power_se_marginal, pvalue, se_from_pvalue  # noqa: E402

SEED = 20261027
ALPHA = 0.05
TARGET = 0.8
DF_GRID = (2.0, 5.0, 10.0, None)  # labels used in most experiments
DF_FULL = (2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0, 30.0, 100.0, None)
RESULTS = Path(__file__).resolve().parent / "results"


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------


def rng_for(name: str) -> np.random.Generator:
    """Independent, reproducible stream per experiment name."""
    return np.random.default_rng([SEED, zlib.crc32(name.encode())])


def label(df) -> str:
    return "z" if df is None else f"df={df:g}"


def crit_for(df, alpha: float = ALPHA) -> float:
    return stats.norm.ppf(1.0 - alpha / 2.0) if df is None else stats.t.ppf(1.0 - alpha / 2.0, df)


def draw_nct(rng, df, ncp, size):
    """Noncentral t draws as (Z + ncp) / sqrt(V/df); ``df=None`` gives N(ncp, 1).

    Built from primitives so that one (Z, V) draw serves every ncp value
    (see ``unknown_df``), and so no scipy ``nct`` routine is involved.
    """
    if df is None:
        return rng.standard_normal(size) + ncp
    z = rng.standard_normal(size) + ncp
    v = rng.chisquare(df, size=size)
    return z / np.sqrt(v / df)


def simulate_table(rng, n, pi_null=0.75, alt_sd=2.0, se_median=0.5, se_sd=0.5):
    """The canonical normal-means-with-estimated-variance model.

    Returns (theta, se_true, se_est): the plug-in statistic theta_hat /
    se_est is exactly noncentral t with ncp = theta / se_true when df is
    finite, and exactly normal when df is None (known SE, no variance
    estimation). This is the family the package assumes, so it isolates
    *what the method does under its own assumptions* from any violation.
    """
    theta = np.where(rng.random(n) < pi_null, 0.0, rng.normal(0.0, alt_sd, n))
    se_true = np.exp(rng.normal(math.log(se_median), se_sd, n))
    return theta, se_true


def estimate_pair(rng, theta, se_true, df):
    theta_hat = theta + se_true * rng.standard_normal(theta.size)
    if df is None:
        se_est = se_true.copy()
    else:
        se_est = se_true * np.sqrt(rng.chisquare(df, theta.size) / df)
    return theta_hat, se_est


def finite_mask(*arrays):
    m = np.isfinite(arrays[0])
    for a in arrays[1:]:
        m &= np.isfinite(a)
    return m


def write_csv(path: Path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: ("" if isinstance(v, float) and math.isnan(v)
                        else f"{v:.6g}" if isinstance(v, float)
                        else v)
                    for k, v in r.items()
                }
            )


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


# ----------------------------------------------------------------------------
# 1. what plug-in power means under noise
# ----------------------------------------------------------------------------


def exp_plugin_power(n=4000, df_grid=DF_GRID, pi_null=0.75, alt_sd=2.0):
    """Single realization per feature, many features = many realizations.

    A user sees ``power(theta_hat, se_est)`` for each feature. The truth is
    ``power(theta, se_true)``. We compare them on the same features, and
    decompose the gap into effect noise (winner's curse; ``se_true`` used)
    and SE noise (``theta`` used). Operationally: among features the user
    would call "powered" (plug-in >= 0.8), what is their real power?
    """
    rng = rng_for("plugin_power")
    theta, se_true = simulate_table(rng, n, pi_null=pi_null, alt_sd=alt_sd)
    rows, curves = [], {}
    for df in df_grid:
        theta_hat, se_est = estimate_pair(rng, theta, se_true, df)
        p_true = power(theta, se_true, df=df)
        pw_plug = power(theta_hat, se_est, df=df)
        pw_eff_noise = power(theta_hat, se_true, df=df)  # effect noisy, SE known
        pw_se_noise = power(theta, se_est, df=df)  # effect known, SE noisy
        flagged = pw_plug >= TARGET
        truly = p_true >= TARGET
        rows.append(
            dict(
                df=label(df),
                n=n,
                mean_true_power=float(p_true.mean()),
                bias_plugin=float((pw_plug - p_true).mean()),
                mae_plugin=float(np.abs(pw_plug - p_true).mean()),
                bias_effect_noise_only=float((pw_eff_noise - p_true).mean()),
                bias_se_noise_only=float((pw_se_noise - p_true).mean()),
                flag_rate=float(flagged.mean()),
                n_flagged=int(flagged.sum()),
                true_power_given_flagged=float(p_true[flagged].mean()) if flagged.any() else math.nan,
                mae_given_flagged=float(np.abs(pw_plug[flagged] - p_true[flagged]).mean()) if flagged.any() else math.nan,
                n_truly_powered=int(truly.sum()),
                flag_rate_given_truly_powered=float(flagged[truly].mean()) if truly.any() else math.nan,
                mean_effect_noise_given_flagged=float((pw_eff_noise - p_true)[flagged].mean()) if flagged.any() else math.nan,
                mean_se_noise_given_flagged=float((pw_se_noise - p_true)[flagged].mean()) if flagged.any() else math.nan,
            )
        )
        curves[df] = (pw_plug, p_true)
    return dict(rows=rows, curves=curves, df_grid=df_grid)


def plot_plugin_power(res, path):
    edges = np.linspace(0.0, 1.0, 11)
    centers = (edges[:-1] + edges[1:]) / 2.0
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    for df, (pw_plug, p_true) in res["curves"].items():
        idx = np.clip(np.digitize(pw_plug, edges[1:-1]), 0, 9)
        y = np.array([p_true[idx == b].mean() if np.any(idx == b) else np.nan for b in range(10)])
        ax.plot(centers, y, marker="o", ms=4, label=label(df))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="calibrated")
    ax.set(xlabel="plug-in power (binned)", ylabel="mean true power of features in the bin",
           title="(a) plug-in power vs true power, same features")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    labels_ = [label(df) for df in res["df_grid"]]
    x = np.arange(len(labels_))
    tp = [r["true_power_given_flagged"] for r in res["rows"]]
    sens = [r["flag_rate_given_truly_powered"] for r in res["rows"]]
    ax.bar(x - 0.2, tp, 0.4, label="true power of features\nflagged 'powered' (plug-in >= 0.8)")
    ax.bar(x + 0.2, sens, 0.4, label="fraction of truly powered\nfeatures that get flagged")
    ax.axhline(TARGET, color="k", ls="--", lw=1)
    ax.set_xticks(x, labels_)
    ax.set_ylim(0, 1)
    ax.set_title("(b) what the 'powered' label is worth")
    ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Plug-in power is a prediction, not a posterior", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 2a. shrunken effect, unshrunk SE
# ----------------------------------------------------------------------------


def exp_shrinkage(n=2000, df_grid=DF_GRID, factors=(1.0, 0.9, 0.7, 0.5)):
    """Stylized shrinkage: reported effect = c * theta_hat, SE and p-value
    unchanged (the p-value is a test of the unshrunk estimate, as in
    lfcShrink-style tables). Two routes a user might take:

    A. power(c * theta_hat, se_est) -- shrunk effect paired with the
       reported SE: the noncentrality is shrunk by c, so power is too low.
    B. se_from_pvalue(c * theta_hat, p) -- shrunk effect inverted through
       the raw p: the recovered SE is *deflated* by exactly c, so the SE
       is wrong, yet the implied power equals the unshrunk plug-in power.
    """
    rng = rng_for("shrinkage")
    theta, se_true = simulate_table(rng, n, pi_null=0.5, alt_sd=1.0, se_sd=0.4)
    rows = []
    for df in df_grid:
        theta_hat, se_est = estimate_pair(rng, theta, se_true, df)
        p_true = power(theta, se_true, df=df)
        pw_unshrunk = power(theta_hat, se_est, df=df)
        p_wald = pvalue(theta_hat, se_est, df)
        for c in factors:
            th_s = c * theta_hat
            pw_a = power(th_s, se_est, df=df)
            se_b = se_from_pvalue(th_s, p_wald, df)
            ok = finite_mask(se_b)
            pw_b = np.full(n, np.nan)
            pw_b[ok] = power(th_s[ok], se_b[ok], df=df)
            ratio = se_b[ok] / se_est[ok]
            rows.append(
                dict(
                    df=label(df),
                    c=c,
                    n=n,
                    bias_A_shrunk_effect_reported_SE_vs_true=float((pw_a - p_true).mean()),
                    bias_A_vs_unshrunk_plugin=float((pw_a - pw_unshrunk).mean()),
                    bias_B_inverted_p_vs_true=float(np.nanmean(pw_b - p_true)),
                    bias_B_vs_unshrunk_plugin=float(np.nanmean(pw_b - pw_unshrunk)),
                    median_recovered_SE_ratio_B=float(np.median(ratio)),
                    max_abs_error_ratio_B_minus_c=float(np.max(np.abs(ratio - c))),
                    bias_unshrunk_plugin_vs_true=float((pw_unshrunk - p_true).mean()),
                )
            )
    return dict(rows=rows, df_grid=df_grid, factors=factors)


def plot_shrinkage(res, path):
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    cs = res["factors"]
    x = np.arange(len(cs))
    for df in res["df_grid"]:
        rr = [r for r in res["rows"] if r["df"] == label(df)]
        a = [r["bias_A_shrunk_effect_reported_SE_vs_true"] for r in rr]
        b = [r["bias_B_inverted_p_vs_true"] for r in rr]
        base = [r["bias_unshrunk_plugin_vs_true"] for r in rr]
        ax.plot(x, a, marker="o", label=f"A: (c*theta, SE) {label(df)}")
        ax.plot(x, b, marker="x", ls="--", label=f"B: (c*theta, SE from p) {label(df)}")
        ax.plot(x, base, color="k", lw=0.8, alpha=0.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, [f"{c:g}" for c in cs])
    ax.set(xlabel="shrinkage factor c applied to the effect (SE and p-value unchanged)",
           ylabel="mean(power - true power)",
           title="Shrunken effect + unshrunk SE: A is pessimistic, B equals the\n"
                 "unshrunk plug-in (thin black) while its SE is wrong by c")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 2b. chi-square-referenced p-values (LRT)
# ----------------------------------------------------------------------------


def exp_lrt(n_grid=(5, 10, 30, 100), n=4000):
    """One-sample normal model with unknown variance, H0: theta = 0.

    t route:  t = ybar / (s/sqrt(n)), p_t ~ t(n-1); the package inverts
              this exactly at every n.
    LRT route: LR = n * log(1 + t^2/(n-1)) ~ chi2(1) (asymptotically).
              Inverting p_LRT with the z quantile recovers
              |ybar| / sqrt(LR), which equals s/sqrt(n) only as n -> inf;
              at small n the ratio depends on the observed t, so it is not
              a correctable constant.
    """
    rng = rng_for("lrt")
    theta = np.where(rng.random(n) < 0.5, 0.0, rng.normal(0.0, 1.5, n))
    rows = []
    for m in n_grid:
        y = rng.normal(theta[:, None], 1.0, (n, m))
        ybar = y.mean(1)
        ss = ((y - ybar[:, None]) ** 2).sum(1)
        se = np.sqrt(ss / (m - 1) / m)  # s / sqrt(n), the SE a table would report
        t = ybar / se
        p_t = pvalue(ybar, se, df=m - 1)
        lr = m * np.log1p(t ** 2 / (m - 1))
        p_lrt = stats.chi2.sf(lr, 1)
        ok_t = finite_mask(p_t) & (p_t > 0)
        ok_l = finite_mask(p_lrt) & (p_lrt > 0)
        ratio_t = se_from_pvalue(ybar[ok_t], p_t[ok_t], df=m - 1) / se[ok_t]
        ratio_l = se_from_pvalue(ybar[ok_l], p_lrt[ok_l], df=None) / se[ok_l]
        rows.append(
            dict(
                n=m,
                features=n,
                ratio_t_mean=float(ratio_t.mean()), ratio_t_sd=float(ratio_t.std()),
                ratio_t_max_abs_err=float(np.max(np.abs(ratio_t - 1))),
                ratio_lrt_mean=float(ratio_l.mean()), ratio_lrt_sd=float(ratio_l.std()),
                ratio_lrt_min=float(ratio_l.min()), ratio_lrt_max=float(ratio_l.max()),
                ratio_lrt_frac_off_by_10pct=float(np.mean(np.abs(ratio_l - 1) > 0.10)),
                spearman_abs_t_vs_ratio_lrt=float(stats.spearmanr(np.abs(t[ok_l]), ratio_l).statistic),
            )
        )
    return dict(rows=rows, n_grid=n_grid)


def plot_lrt(res, path):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    x = np.arange(len(res["n_grid"]))
    mins = [r["ratio_lrt_min"] for r in res["rows"]]
    maxs = [r["ratio_lrt_max"] for r in res["rows"]]
    ax.fill_between(x, mins, maxs, alpha=0.3, label="LRT p-value inverted with z quantile: range of recovered/true SE")
    ax.plot(x, [r["ratio_lrt_mean"] for r in res["rows"]], "o-", color="C0", label="LRT route mean")
    ax.plot(x, [r["ratio_t_mean"] for r in res["rows"]], "s-k", label="t route (df = n-1) mean (sd ~ 1e-13)")
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_xticks(x, [f"n={m}" for m in res["n_grid"]])
    ax.set(ylabel="recovered SE / true SE", title="chi-square-referenced p-values: exact only asymptotically,\nstatistic-dependent at small n")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 2c. rank-based p-values
# ----------------------------------------------------------------------------


def exp_rank_test(n=1000, m=10):
    """Two-group normal data (m per group), sigma = 1.

    The effect column is the difference in means; its SE (pooled) is known
    and exact. The t-test p-value encodes it (recovered/true == 1). The
    Wilcoxon p-value does not: it is a function of ranks, so the SE
    "recovered" from it is unrelated noise, and the SE it suggests is
    wrong by tens of percent for most features.
    """
    rng = rng_for("rank")
    theta = np.where(rng.random(n) < 0.7, 0.0, rng.normal(0.0, 1.5, n))
    a = rng.normal(theta[:, None], 1.0, (n, m))
    b = rng.normal(0.0, 1.0, (n, m))
    th = a.mean(1) - b.mean(1)
    ss = ((a - a.mean(1, keepdims=True)) ** 2).sum(1) + ((b - b.mean(1, keepdims=True)) ** 2).sum(1)
    se = np.sqrt(ss / (2 * m - 2) * 2.0 / m)
    df = 2 * m - 2
    p_t = pvalue(th, se, df)
    p_w = np.array(
        [stats.mannwhitneyu(a[i], b[i], alternative="two-sided", method="asymptotic").pvalue for i in range(n)]
    )
    ok = finite_mask(p_t, p_w) & (p_t > 0) & (p_w > 0)
    ratio_t = se_from_pvalue(th[ok], p_t[ok], df) / se[ok]
    ratio_w = se_from_pvalue(th[ok], p_w[ok], df) / se[ok]
    ratio_w_z = se_from_pvalue(th[ok], p_w[ok], None) / se[ok]
    q = lambda v: (float(np.nanquantile(v, 0.05)), float(np.nanmedian(v)), float(np.nanquantile(v, 0.95)))  # noqa: E731
    t_lo, t_med, t_hi = q(ratio_t)
    w_lo, w_med, w_hi = q(ratio_w)
    wz_lo, wz_med, wz_hi = q(ratio_w_z)
    rw = ratio_w[np.isfinite(ratio_w)]
    stat = np.abs(th[ok] / se[ok])
    row = dict(
        n=n, m_per_group=m,
        spearman_abs_stat_vs_p_t=float(stats.spearmanr(stat, p_t[ok]).statistic),
        spearman_abs_stat_vs_p_wilcoxon=float(stats.spearmanr(stat, p_w[ok]).statistic),
        ratio_t_q05=t_lo, ratio_t_median=t_med, ratio_t_q95=t_hi,
        ratio_wilcoxon_tinv_q05=w_lo, ratio_wilcoxon_tinv_median=w_med, ratio_wilcoxon_tinv_q95=w_hi,
        ratio_wilcoxon_zinv_q05=wz_lo, ratio_wilcoxon_zinv_median=wz_med, ratio_wilcoxon_zinv_q95=wz_hi,
        frac_wilcoxon_off_by_20pct=float(np.mean(np.abs(rw - 1) > 0.2)),
        frac_wilcoxon_off_by_50pct=float(np.mean(np.abs(rw - 1) > 0.5)),
    )
    return dict(rows=[row], hist=(np.log10(ratio_t[np.isfinite(ratio_t)]), np.log10(rw)))


def plot_rank(res, path):
    lt, lw = res["hist"]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    bins = np.linspace(-1, 1, 81)
    ax.hist(lw, bins=bins, alpha=0.6, label="Wilcoxon p-value inverted (t quantile)")
    ax.hist(lt, bins=bins, alpha=0.9, label="t-test p-value inverted")
    ax.axvline(0, color="k", lw=0.8)
    ticks = [-1, -0.5, 0, 0.5, 1]
    ax.set_xticks(ticks, [f"{10 ** v:g}x" for v in ticks])
    ax.set(xlabel="recovered SE / true SE (log scale)", ylabel="features",
           title="Rank-based p-values carry no SE: recovered SE is noise")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 3. unknown df: the bracket and the frontier
# ----------------------------------------------------------------------------


NCP_GRID = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.8, 3.5, 4.3, 5.0, 6.0,
                     7.0, 8.0, 10.0, 12.0, 15.0, 20.0])


def exp_unknown_df(ncp_grid=NCP_GRID, n_mc=100_000, df_full=DF_FULL, target=TARGET):
    """(a) Realized rejection rate (Monte Carlo) vs the package's exact
           ``power``, and inside ``power_bounds`` for every df in [2, inf).
       (b) Frontier geometry: p_at_power across df, the consistency
           round trip, and the reversal at fixed p-value.
    """
    rng = rng_for("unknown_df")
    exact = {df: power(ncp_grid, 1.0, df=df) for df in df_full}
    lo, hi = power_bounds(ncp_grid, 1.0)  # df_low=2, df_high=None
    # 5 sigma of Monte Carlo error, using the worst-case p(1-p) = 1/4
    tol = np.full(len(ncp_grid), 5.0 * 0.5 / math.sqrt(n_mc)) + 1e-9
    rows = []
    mc = {}
    for df in df_full:
        crit = crit_for(df)
        z = rng.standard_normal(n_mc)
        denom = None if df is None else np.sqrt(rng.chisquare(df, n_mc) / df)
        for k, ncp in enumerate(ncp_grid):
            stat = z + ncp if denom is None else (z + ncp) / denom
            rate = np.mean(np.abs(stat) > crit)
            mc[(df, k)] = rate
            e = exact[df][k]
            rows.append(
                dict(
                    ncp=float(ncp), df=label(df), exact_power=float(e), mc_power=float(rate),
                    abs_err_mc_vs_exact=float(abs(rate - e)), mc_tol=float(tol[k]),
                    bound_low=float(lo[k]), bound_high=float(hi[k]),
                    inside_bracket=bool(lo[k] - tol[k] <= rate <= hi[k] + tol[k]),
                )
            )
    # monotone in df at fixed ncp (exact)
    dfs_finite = [d for d in df_full if d is not None]
    seq = np.stack([exact[d] for d in dfs_finite] + [exact[None]])
    monotone = bool(np.all(np.diff(seq, axis=0) >= -1e-12))

    # (b) frontier
    p_front = {}
    frows = []
    p0 = p_at_power(target, df=2.0)  # the df = 2 frontier p-value
    for df in df_full:
        pf = p_at_power(target, df=df)
        p_front[df] = pf
        crit = crit_for(df)
        stat_needed = stats.norm.isf(pf / 2) if df is None else stats.t.isf(pf / 2, df)
        roundtrip = float(power(stat_needed, 1.0, df=df))
        stat_at_p0 = stats.norm.isf(p0 / 2) if df is None else stats.t.isf(p0 / 2, df)
        frows.append(
            dict(
                df=label(df), crit_0p05=float(crit), ncp_needed_for_target=float(stat_needed),
                p_at_target=float(pf), neglog10_p_at_target=float(-np.log10(pf)),
                power_back_from_p=float(roundtrip),
                abs_err_roundtrip=float(abs(roundtrip - target)),
                power_at_fixed_p_df2_frontier=float(power(stat_at_p0, 1.0, df=df)),
                ncp_at_fixed_p_df2_frontier=float(stat_at_p0),
            )
        )
    frows.sort(key=lambda r: 1e9 if r["df"] == "z" else float(r["df"][3:]))
    ordering = (
        frows[0]["p_at_target"] > frows[-1]["p_at_target"],  # df=2 frontier p > z frontier p (sits lower)
        frows[0]["power_at_fixed_p_df2_frontier"] >= frows[-1]["power_at_fixed_p_df2_frontier"],  # smaller df -> more power at fixed p
    )
    return dict(rows=rows, frontier_rows=frows, ncp_grid=ncp_grid, df_full=df_full, mc=mc,
                exact=exact, lo=lo, hi=hi, monotone_in_df=monotone, frontier_ordering=ordering)


def plot_unknown_df(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    x = res["ncp_grid"]
    ax.fill_between(x, res["lo"], res["hi"], alpha=0.2, label="power_bounds: [df=2, z]")
    for df in res["df_full"]:
        ax.plot(x, res["exact"][df], lw=1.0, label=label(df))
    for df in (d for d in (2.0, 5.0, None) if d in res["df_full"]):
        ax.plot(x, [res["mc"][(df, i)] for i in range(len(x))], "o", ms=3, mfc="none",
                label=f"Monte Carlo {label(df)}")
    ax.set(xlabel="noncentrality |theta/se|", ylabel="power",
           title="(a) exact power, bracket, and realized rejection rate (n = 1e5)")
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1]
    fr = res["frontier_rows"]
    xs = [r["df"] for r in fr]
    ys = [r["neglog10_p_at_target"] for r in fr]
    ax.plot(range(len(fr)), ys, "o-")
    ax.axhline(ys[-1], color="k", ls="--", lw=1, label="z asymptote")
    ax.set_xticks(range(len(fr)), xs, rotation=45)
    ax.set(xlabel="assumed df", ylabel="-log10 p of the power = 0.8 frontier",
           title="(b) frontier height: smaller df sits lower on the volcano plot")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 3b. SE-uncertainty bound: coverage and de-biasing (closes the loop on #1)
# ----------------------------------------------------------------------------


def exp_se_bounds(n=1500, df_grid=(2.0, 5.0, 10.0, None), confidence=0.95):
    """Two questions about the SE-uncertainty machinery:

    1. Coverage: does ``power_se_bounds(theta_hat, se_est, confidence)``
       actually contain the quantity it brackets, ``power(theta_hat,
       se_true)``, at the nominal rate? (It should, by construction:
       the bracket is a monotone map of a chi-square CI for sigma.)
    2. De-biasing: how much of the issue-#1 optimism does the SE-aware
       quantity remove? Compare plug-in, marginal and the lower bound
       against the realized power ``power(theta, se_true)``.
    """
    rng = rng_for("se_bounds")
    theta, se_true = simulate_table(rng, n, pi_null=0.75, alt_sd=2.0)
    rows = []
    for df in df_grid:
        theta_hat, se_est = estimate_pair(rng, theta, se_true, df)
        plug = power(theta_hat, se_est, df=df)
        marg = power_se_marginal(theta_hat, se_est, df=df)
        low, high = power_se_bounds(theta_hat, se_est, df=df, confidence=confidence)
        true_at_obs = power(theta_hat, se_true, df=df)  # bracket target
        true_pow = power(theta, se_true, df=df)  # what issue #1 really cares about
        covered = (low <= true_at_obs) & (true_at_obs <= high)
        rows.append(
            dict(
                df=label(df),
                n=n,
                confidence=confidence,
                coverage=float(covered.mean()),
                bias_plug=float((plug - true_pow).mean()),
                bias_marg=float((marg - true_pow).mean()),
                bias_low=float((low - true_pow).mean()),
                mae_plug=float(np.abs(plug - true_pow).mean()),
                mae_marg=float(np.abs(marg - true_pow).mean()),
                mae_low=float(np.abs(low - true_pow).mean()),
                frac_plug_at_target=float((plug >= TARGET).mean()),
                frac_marg_at_target=float((marg >= TARGET).mean()),
                frac_low_at_target=float((low >= TARGET).mean()),
                frac_true_at_target=float((true_pow >= TARGET).mean()),
                mean_width=float((high - low).mean()),
            )
        )
    return dict(rows=rows, df_grid=df_grid, confidence=confidence)


def plot_se_bounds(res, path):
    labels_ = [label(df) for df in res["df_grid"]]
    x = np.arange(len(labels_))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    cov = [r["coverage"] for r in res["rows"]]
    ax.bar(x, cov, 0.6)
    ax.axhline(res["confidence"], color="k", ls="--", lw=1, label=f"nominal {res['confidence']:.0%}")
    ax.set_xticks(x, labels_)
    ax.set_ylim(0, 1)
    ax.set(ylabel="coverage", title="(a) power_se_bounds coverage vs realized power")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    for key, name in (("bias_plug", "plug-in"), ("bias_marg", "marginal"), ("bias_low", "lower bound")):
        ax.plot(x, [r[key] for r in res["rows"]], marker="o", label=name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, labels_)
    ax.set(ylabel="mean(power - true power)", title="(b) bias vs realized power (issue #1)")
    ax.legend(fontsize=8)
    fig.suptitle("SE-uncertainty bounds and de-biased power", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. se_from_pvalue round trip at tiny df and tiny p
# ----------------------------------------------------------------------------


def exp_roundtrip(df_grid=(1.0, 2.0, 3.0, 5.0, 10.0, None), ncp_grid=(0.5, 1, 2, 4, 8, 16, 30), n=4000):
    rng = rng_for("roundtrip")
    rows = []
    for df in df_grid:
        for ncp in ncp_grid:
            t = draw_nct(rng, df, ncp, n)
            se = np.exp(rng.normal(math.log(0.3), 0.5, n))
            th = t * se
            p = pvalue(th, se, df)
            ok = p > 0
            rec = se_from_pvalue(th[ok], p[ok], df) / se[ok]
            row = dict(
                df=label(df), ncp=float(ncp), n=int(ok.sum()),
                max_rel_err=float(np.max(np.abs(rec - 1))),
                min_p=float(p.min()),
            )
            if df is not None:
                zinv = se_from_pvalue(th[ok], p[ok], None) / se[ok]
                row["median_inflation_if_z_inversion"] = float(np.median(zinv))
                row["inflation_at_alpha_boundary_t_over_z"] = float(crit_for(df) / crit_for(None))
            rows.append(row)
    return dict(rows=rows)


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------


EXPERIMENTS = ("plugin_power", "shrinkage", "lrt", "rank_test", "unknown_df", "se_bounds", "roundtrip")
QUICK = dict(
    plugin_power=dict(n=600),
    shrinkage=dict(n=300),
    lrt=dict(n=500, n_grid=(5, 10, 30)),
    rank_test=dict(n=120, m=8),
    unknown_df=dict(n_mc=10_000, df_full=(2.0, 3.0, 10.0, None)),
    se_bounds=dict(n=200),
    roundtrip=dict(n=300),
)


def run(selected=EXPERIMENTS, overrides=None, outdir=RESULTS, make_figures=True):
    overrides = overrides or {}
    outdir.mkdir(parents=True, exist_ok=True)
    summary, timings = {}, {}
    for name in selected:
        t0 = time.time()
        kw = overrides.get(name, {})
        if name == "plugin_power":
            res = exp_plugin_power(**kw)
            write_csv(outdir / "plugin_power.csv", res["rows"])
            summary[name] = res["rows"]
            if make_figures:
                plot_plugin_power(res, outdir / "fig_plugin_power.png")
        elif name == "shrinkage":
            res = exp_shrinkage(**kw)
            write_csv(outdir / "shrinkage.csv", res["rows"])
            summary[name] = res["rows"]
            if make_figures:
                plot_shrinkage(res, outdir / "fig_shrinkage.png")
        elif name == "lrt":
            res = exp_lrt(**kw)
            write_csv(outdir / "lrt.csv", res["rows"])
            summary[name] = res["rows"]
            if make_figures:
                plot_lrt(res, outdir / "fig_lrt.png")
        elif name == "rank_test":
            res = exp_rank_test(**kw)
            write_csv(outdir / "rank_test.csv", res["rows"])
            summary[name] = res["rows"]
            if make_figures:
                plot_rank(res, outdir / "fig_rank_test.png")
        elif name == "unknown_df":
            res = exp_unknown_df(**kw)
            write_csv(outdir / "unknown_df.csv", res["rows"])
            write_csv(outdir / "unknown_df_frontier.csv", res["frontier_rows"])
            rows = res["rows"]
            summary[name] = dict(
                max_abs_err_mc_vs_exact=max(r["abs_err_mc_vs_exact"] for r in rows),
                all_inside_bracket=all(r["inside_bracket"] for r in rows),
                n_checks=len(rows),
                monotone_in_df=res["monotone_in_df"],
                frontier=res["frontier_rows"],
                frontier_df2_lower_than_z=res["frontier_ordering"][0],
                smaller_df_more_power_at_fixed_p=res["frontier_ordering"][1],
            )
            if make_figures:
                plot_unknown_df(res, outdir / "fig_unknown_df.png")
        elif name == "se_bounds":
            res = exp_se_bounds(**kw)
            write_csv(outdir / "se_bounds.csv", res["rows"])
            summary[name] = res["rows"]
            if make_figures:
                plot_se_bounds(res, outdir / "fig_se_bounds.png")
        elif name == "roundtrip":
            res = exp_roundtrip(**kw)
            write_csv(outdir / "roundtrip.csv", res["rows"])
            rows = res["rows"]
            summary[name] = dict(
                max_rel_err_over_all=max(r["max_rel_err"] for r in rows),
                min_p_seen=min(r["min_p"] for r in rows),
                rows=rows,
            )
        else:
            raise ValueError(name)
        timings[name] = round(time.time() - t0, 2)
        print(f"  {name:14s} {timings[name]:6.2f}s", flush=True)
    summary["_timings_s"] = timings
    write_json(outdir / "summary.json", summary)
    return summary


def print_summary(summary):
    def f(v, d=3):
        return "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"

    if "plugin_power" in summary:
        print("\n== 1. plug-in power vs true power (same features) ==")
        print(f"{'df':>6} {'bias':>8} {'MAE':>6} {'flag%':>6} {'true|flag':>9} {'flag|true':>9}  decomposition given flagged (effect / SE noise)")
        for r in summary["plugin_power"]:
            print(f"{r['df']:>6} {f(r['bias_plugin']):>8} {f(r['mae_plugin']):>6} {f(100 * r['flag_rate'], 1):>6} "
                  f"{f(r['true_power_given_flagged']):>9} {f(r['flag_rate_given_truly_powered']):>9}   "
                  f"{f(r['mean_effect_noise_given_flagged'])} / {f(r['mean_se_noise_given_flagged'])}")

    if "shrinkage" in summary:
        print("\n== 2a. shrunken effect (c * theta), SE and p unchanged ==")
        print(f"{'df':>6} {'c':>4} {'A bias vs true':>15} {'B bias vs true':>15} {'B bias vs unshrunk':>18} {'SE ratio B':>10} {'|ratio-c| max':>13}")
        for r in summary["shrinkage"]:
            print(f"{r['df']:>6} {r['c']:>4} {f(r['bias_A_shrunk_effect_reported_SE_vs_true']):>15} {f(r['bias_B_inverted_p_vs_true']):>15} "
                  f"{f(r['bias_B_vs_unshrunk_plugin'], 5):>18} {f(r['median_recovered_SE_ratio_B']):>10} {f(r['max_abs_error_ratio_B_minus_c'], 1):>13}")

    if "lrt" in summary:
        print("\n== 2b. LRT (chi-square) p-values inverted with the z quantile ==")
        print(f"{'n':>5} {'t route max|err|':>16} {'LRT ratio mean':>14} {'sd':>7} {'min':>7} {'max':>7} {'% off >10%':>11} {'rho(|t|,ratio)':>13}")
        for r in summary["lrt"]:
            print(f"{r['n']:>5} {f(r['ratio_t_max_abs_err'], 1):>16} {f(r['ratio_lrt_mean']):>14} {f(r['ratio_lrt_sd']):>7} "
                  f"{f(r['ratio_lrt_min']):>7} {f(r['ratio_lrt_max']):>7} {f(100 * r['ratio_lrt_frac_off_by_10pct'], 1):>11} {f(r['spearman_abs_t_vs_ratio_lrt']):>13}")

    if "rank_test" in summary:
        r = summary["rank_test"][0]
        print("\n== 2c. rank-based p-values ==")
        print(f"  Spearman(|stat|, p):  t = {f(r['spearman_abs_stat_vs_p_t'])}   Wilcoxon = {f(r['spearman_abs_stat_vs_p_wilcoxon'])}")
        print(f"  recovered/true SE, t route:  median {f(r['ratio_t_median'], 6)}  [q05 {f(r['ratio_t_q05'], 6)}, q95 {f(r['ratio_t_q95'], 6)}]")
        print(f"  recovered/true SE, Wilcoxon: median {f(r['ratio_wilcoxon_tinv_median'])}  [q05 {f(r['ratio_wilcoxon_tinv_q05'])}, q95 {f(r['ratio_wilcoxon_tinv_q95'])}]"
              f"  off by >20%: {100 * r['frac_wilcoxon_off_by_20pct']:.1f}%  >50%: {100 * r['frac_wilcoxon_off_by_50pct']:.1f}%")

    if "unknown_df" in summary:
        u = summary["unknown_df"]
        print(f"\n== 3. unknown df ==")
        print(f"  Monte Carlo vs exact: max |err| = {f(u['max_abs_err_mc_vs_exact'], 4)} over {u['n_checks']} (ncp, df) checks; all inside bracket: {u['all_inside_bracket']}; monotone in df: {u['monotone_in_df']}")
        print(f"  {'df':>7} {'crit':>6} {'ncp@0.8':>8} {'p@0.8':>9} {'-log10p':>8} {'power@p(df=2 frontier)':>22}")
        for r in u["frontier"]:
            print(f"  {r['df']:>7} {f(r['crit_0p05'], 2):>6} {f(r['ncp_needed_for_target'], 2):>8} {f(r['p_at_target'], 4):>9} "
                  f"{f(r['neglog10_p_at_target'], 2):>8} {f(r['power_at_fixed_p_df2_frontier']):>22}")
        print(f"  df=2 frontier sits lower than z frontier: {u['frontier_df2_lower_than_z']};  at fixed p-value smaller df => more power: {u['smaller_df_more_power_at_fixed_p']}")

    if "se_bounds" in summary:
        print("\n== 3b. SE-uncertainty bound (closes the loop on issue #1) ==")
        print(f"{'df':>6} {'coverage':>8} {'bias_plug':>10} {'bias_marg':>10} {'bias_low':>10} {'width':>7} {'@tgt:plug/marg/low/true':>24}")
        for r in summary["se_bounds"]:
            print(f"{r['df']:>6} {f(r['coverage']):>8} {f(r['bias_plug']):>10} {f(r['bias_marg']):>10} {f(r['bias_low']):>10} "
                  f"{f(r['mean_width']):>7} "
                  f"{f(r['frac_plug_at_target'])}/{f(r['frac_marg_at_target'])}/{f(r['frac_low_at_target'])}/{f(r['frac_true_at_target'])}")

    if "roundtrip" in summary:
        print("\n== 4. se_from_pvalue round trip ==")
        print(f"  max relative error over all (df, ncp): {summary['roundtrip']['max_rel_err_over_all']:.2e};  smallest p recovered: {summary['roundtrip']['min_p_seen']:.2e}")
        print(f"  {'df':>6} {'ncp':>4} {'max rel err':>12} {'min p':>9} {'z-inv inflation median':>23} {'t*/z*':>6}")
        for r in summary["roundtrip"]["rows"]:
            print(f"  {r['df']:>6} {r['ncp']:>4.1f} {r['max_rel_err']:>12.1e} {r['min_p']:>9.2e} "
                  f"{f(r.get('median_inflation_if_z_inversion'), 2):>23} {f(r.get('inflation_at_alpha_boundary_t_over_z'), 2):>6}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small sizes (smoke test / slow machines)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--only", nargs="*", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    ap.add_argument("--outdir", type=Path, default=RESULTS)
    args = ap.parse_args(argv)
    print(f"pypowervolcano simulation benchmarks (seed {SEED}) -> {args.outdir}")
    summary = run(args.only, QUICK if args.quick else None, args.outdir, not args.no_figures)
    print_summary(summary)


if __name__ == "__main__":
    main()
