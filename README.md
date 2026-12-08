# pypowervolcano

Power-aware volcano plots for any effect-scale results table. Model-agnostic by construction: the package never sees a DESeq2, edgeR or limma object, it only needs the three numbers that determine statistical power: the effect estimate, its standard error, and the residual degrees of freedom.

Companion to the R package [volcano_power_plots](https://github.com/tpaixao/volcano_power_plots), which is DESeq2-specific; this one implements the generalized core and is deliberately adapter-free.

## Inputs and assumptions

Every function takes `(estimate, se, df)` arrays:

- `estimate`: effect estimate on any additive scale (log fold change, log hazard ratio, ...);
- `se`: its standard error, same units;
- `df`: residual degrees of freedom. `None` means the asymptotic (z) assumption; a finite value switches to the noncentral t family, exact for t statistics and recovering z as df grows.

Statistically, this is a Wald-style assumption: the null reference of the statistic `estimate/se` must be standard normal (`df=None`) or Student t with the residual df (finite df). That covers Wald z-tests, plain t-tests, limma moderated t, and edgeR quasi-likelihood F-tests (an `F(1, df)` is just a squared t). It explicitly excludes anything where the effect is not proportional to the test statistic: rank-based tests (Wilcoxon, Kolmogorov-Smirnov), likelihood-ratio or score tests referenced to chi-square, and permutation p-values; for those, `se_from_pvalue` returns garbage and `power` is meaningless. With finite df the package also assumes one `(estimate, se, df)` triple fully characterizes the reference distribution per feature: shrunken effect estimators (apeglm-style log2FC shrinkage, where theta is shrunk but the SE is not) bias the plug-in noncentrality.

## The math

Power is plug-in (conditional on the observed SE, a prediction, not a posterior):

```
power = P(|T| > t_{1 - alpha/2, df}),  T ~ noncentral t(df, ncp = estimate / se)
```

(the normal limit when `df is None`). All tail probabilities include both tails, so `power(0, se, ...) == alpha` exactly.

Key structural fact: with fixed `(df, alpha)` the statistic `|theta/se|` is sufficient for power, so on a volcano plot (x = effect, y = -log10 p) power is a monotone function of height alone and the power = target frontier is a horizontal line. `p_at_power()` returns the p-value of that line. This is what makes the whole thing model-agnostic: placing the frontier needs no per-gene plumbing, only `(df, alpha, target)`.

## When df is unknown

If the residual df is genuinely unknown, the z assumption is not silent: at alpha = 0.05 the critical value is 4.30 at df = 2 versus 1.96 under z, so the same effect/SE ratio that looks comfortably powered under z may be undetectable under t (at ncp = 2, z-based power is 0.52 versus 0.22 at df = 2). Instead of a point default, the package brackets the truth:

```python
from pypowervolcano import power_bounds, mde_bounds

lo, hi = power_bounds(theta, se)   # (power at df=2, power at z)
m_lo, m_hi = mde_bounds(se)        # (MDE at z, MDE at df=2)
```

In the volcano plot the unknown-df regime colors points by the conservative bound (power at df = 2, at the known ncp = estimate/se) and turns the target frontier into a shaded band between the z and df = 2 lines: above the band, power >= target under every df in [2, inf); below it, under target under every df; inside, the unknown df decides. One subtlety worth internalizing: at a fixed ncp smaller df means less power (that is the coloring bound), but at a fixed p-value smaller df means a larger statistic and therefore more power, which is why the df = 2 frontier sits lower on the plot than the z frontier.

## When the SE is itself estimated

Plug-in power conditions on the observed SE as if it were exact. But the SE is usually *estimated* from data, and at small df it is very uncertain: `df * se^2 / sigma^2 ~ chi2(df)`. Because power is convex in `1/se`, a downward-fluctuated SE inflates the noncentrality, so plug-in power is systematically optimistic exactly where it matters most — at df = 2 the mean overstatement is ~0.11, and among features you would call "powered" (plug-in >= 0.8) the true power is only ~0.55. Two remedies, both still needing only `(estimate, se, df)`:

```python
from pypowervolcano import power_se_bounds, power_se_marginal

lo, hi = power_se_bounds(theta, se, df)   # power interval from a CI on sigma
pw = power_se_marginal(theta, se, df)      # power averaged over sigma ~ chi2
```

- `power_se_bounds` maps a `confidence`-level chi-square interval for the true SE onto power (power decreases in the SE, so the lower bound uses the upper SE). It is the SE-uncertainty analog of `power_bounds`: it removes the SE-noise component of the optimism and turns a point claim into an honest interval.
- `power_se_marginal` integrates power over the chi-square distribution of the SE, removing the convexity bias and giving the expected power given the observed SE. It removes the SE-noise component but *not* the winner's curse on the effect estimate; that part needs effect shrinkage (limma moderation, apeglm-style priors), which is a caller-side choice.

With `df=None` the SE is known, and both return the plug-in power (a zero-width interval). In the volcano plot, pass `se_uncertainty=True` to color points by the conservative lower bound from `power_se_bounds` (`se_confidence` sets the level) instead of plug-in power.

## SE from a p-value

Any tool that reports an effect and a raw two-sided p-value has already told you the SE:

```python
from pypowervolcano import se_from_pvalue

se = se_from_pvalue(theta, p_raw, df=df)   # SE = |theta| / q_{1 - p/2}
```

Exact recovery, provided the p-value is raw (FDR-adjusted p breaks the inversion) and comes from an effect-scale test (Wald, t, moderated t). Rank-based tests must be rejected upstream: there the effect is not the test statistic, so no SE lives in the p-value. Genes with `estimate == 0` or `pvalue == 1` return nan. Two precision notes: the quantile is taken with `isf(p/2)`, not `ppf(1 - p/2)`, because the latter loses all precision for p below ~1e-16; and if the underlying test was a t but you invert with the z quantile, the recovered SE is inflated by the factor t*/z* (1.14x at df = 10, 2.2x at df = 2), which is silently conservative. DESeq2 is self-consistent here as a unit test: its Wald p-values are normal-based, so the recovered SE matches `lfcSE` to machine precision.

## Documentation

Markdown docs in `docs/`:

- [Getting started](docs/index.md): install and minimal tour
- [API reference](docs/api.md): every function, arguments, guarantees
- [Methods](docs/methods.md): the math, the numerics, the unknown-df geometry

## Quickstart

```python
import numpy as np
from pypowervolcano import (
    power, power_bounds, power_se_bounds, power_se_marginal,
    se_from_pvalue, mde, volcano,
)

pw = power(theta, se, df=4)            # exact noncentral-t power, vectorized
lo, hi = power_bounds(theta, se)       # df unknown: [df=2, z] interval
slo, shi = power_se_bounds(theta, se, df=4)  # SE-uncertainty interval
pw_m = power_se_marginal(theta, se, df=4)    # SE-averaged power
se_rec = se_from_pvalue(theta, p_raw, df=4)
m = mde(se, df=4, target_power=0.8)

fig, ax = volcano(theta, se, pvalue=p_raw, df=4)                    # frontier line
fig, ax = volcano(theta, se, pvalue=p_raw, df=4, se_uncertainty=True)  # color by lower bound
fig, ax = volcano(theta, se, pvalue=p_raw, df=None)                 # frontier band
```

Per-gene df arrays work everywhere (limma moderated t df, edgeR QL denominator df, Satterthwaite), including as point colors and a median-df reference frontier in the plot.

## API

| function | what it does |
|---|---|
| `power(estimate, se, df, alpha)` | two-sided plug-in power, z or noncentral t |
| `power_bounds(estimate, se, df_low, df_high)` | interval when df is unknown |
| `power_se_bounds(estimate, se, df, alpha, confidence)` | power interval from SE estimation uncertainty |
| `power_se_marginal(estimate, se, df, alpha)` | power averaged over the SE's sampling distribution |
| `mde(se, df, alpha, target_power)` | minimum detectable effect (exact brentq, not the z closed form) |
| `mde_bounds(se, ...)` | MDE interval when df is unknown |
| `p_at_power(target_power, df, alpha)` | p-value of the power frontier line |
| `power_table(estimate, se, ...)` | dict of arrays with power or bounds attached |
| `pvalue(estimate, se, df)` | two-sided p-value of the statistic |
| `se_from_pvalue(estimate, pvalue, df)` | SE recovered from a raw p-value |
| `volcano(estimate, se, pvalue, df, ...)` | the plot |

## Numerical notes

Two-sided t power is computed through the noncentral F (`|T| > t*` iff `T^2 > t*^2`, and `T^2 ~ F(1, df, ncp^2)`) rather than scipy's `nct`, which returns NaN for `|ncp|` beyond ~8 at small df. The `ncf.sf` route matches adaptive quadrature to ~1e-14 over the whole ncp range; it is broken exactly at `nc = 0`, where the answer is alpha by construction of the critical value, and that case is patched explicitly. All power values are exact at the boundary: `power(0, se, ...) == alpha`.

The SE-averaged power (`power_se_marginal`) is integrated with generalized Gauss-Laguerre quadrature matched to the chi-square kernel, vectorized across features, and is exact for the polynomial part of the integrand; for `df >= 300` it returns the plug-in power, since the SE correction is then below ~1e-3.

## Limitations

- Plug-in SE is the default for `power`: power conditional on the observed SE is a prediction, not a posterior statement. `power_se_bounds` and `power_se_marginal` account for SE estimation uncertainty, but neither removes the winner's curse on the effect estimate, which needs effect shrinkage applied upstream.
- The inversion needs raw p-values from effect-scale tests.
- The statistics assume a Wald-style test: null reference of `estimate/se` is normal (df=None) or Student t (finite df). Rank-based tests, LRT/score tests with chi-square reference, and permutation p-values are out of scope; see the "Test-family assumptions" section of docs/methods.md for the full list of covered families and the shrunken-estimator caveat.
- For paired or longitudinal designs the df (and the n behind prospective scaling) must come from the design; Satterthwaite or Kenward-Roger values plug in directly as per-gene df arrays.

## Development

```bash
uv venv .venv && uv pip install -e ".[test]" --python .venv/bin/python
.venv/bin/python -m pytest
```

MIT license.