# How many runs does a decision need?

This is the second half of the research question, and it has a precise answer.

## Why one run proves nothing

Repeat the same maneuver, on the same build, on the same floor, and the numbers
move. Measured over 10 runs of the golden build:

| metric | maneuver | mean | sd |
|---|---|---|---|
| `odometry_distance_error_abs_pct` | straight_1m | 0.24 % | 0.32 % |
| `final_position_error_cm` | straight_1m | 1.03 cm | 0.17 cm |
| `stopping_distance_cm` | stop_distance | 0.75 cm | 0.27 cm |
| `odom_vs_camera_ate_cm` | figure_eight | 0.29 cm | 0.13 cm |

The spread comes from wheel slip, floor texture, the exact phase of the encoder
quantisation, and where the wheels happened to be standing. None of it is
measurement error — the oracle contributes about 0.05 cm.

So a single run against a threshold is not a test, it is a coin toss with a
biased coin. Two runs of the *same* build can differ by more than the difference
between a good build and a mildly regressed one. The question "did this build
pass?" is a question about the distribution's location, and it needs a rule.

## Stating the requirement so it can be tested

A specification like "RMS trajectory error shall be below 3 cm" is not directly
testable, because no finite number of runs can distinguish a true mean of
2.999 cm from 3.001 cm. Every practical acceptance test therefore needs an
**indifference zone**: a band inside which either verdict is acceptable.

```yaml
odom_vs_camera_ate_cm:
  limit: 1.2          # H1: the build is bad at or above this
  indifference: 0.5   # H0: the build is good at or below limit - indifference
```

This declares two simple hypotheses:

* **H0** (accept): true mean ≤ 0.7 cm
* **H1** (reject): true mean ≥ 1.2 cm

Shrinking the indifference zone towards zero sends the required run count to
infinity. Stating it explicitly is not a fudge — it is the honest admission that
the specification itself does not distinguish 1.19 from 1.21.

## Three ways to decide, and what each costs

### Fixed-n, textbook

The classical one-sided sample size,

```
n = ((t_alpha + t_beta) * sigma / (mu1 - mu0))^2
```

evaluated with the t multipliers rather than normal ones, because at these
sample sizes the normal approximation understates the requirement. Always runs
exactly `n` runs, whatever the data show.

### Fixed-n, habit

Whatever round number a team actually uses — ten runs, or thirty. Reported by
`experiment sprt-vs-fixed` **with its realised error rates**, which is usually
the uncomfortable part: a habitual count is either wastefully large or silently
underpowered, and nobody checks which.

### Sequential (SPRT)

After each run, accumulate the log-likelihood ratio

$$\Lambda_n = \sum_i \log \frac{f_1(x_i)}{f_0(x_i)}$$

and compare it with two boundaries that depend only on the error rates:

$$A = \log\frac{1-\beta}{\alpha}, \qquad B = \log\frac{\beta}{1-\alpha}$$

Cross `A` → reject. Cross `B` → accept. Otherwise run again.

## What the sequential test actually saves

Measured by simulating the whole procedure end to end (3000 trials per point,
`alpha = 0.05`, `beta = 0.10`, truncation at `n_max = 60`):

| effect size (Δ/σ) | fixed-n | SPRT mean runs, good build | saving | realised α | realised β |
|---|---|---|---|---|---|
| 0.40 | 56 | 26.5 | **53 %** | 0.069 | 0.091 |
| 0.50 | 36 | 18.4 | **49 %** | 0.047 | 0.075 |
| 0.75 | 17 | 9.2 | **46 %** | 0.034 | 0.064 |
| 1.00 | 11 | 5.9 | **46 %** | 0.030 | 0.052 |
| 1.35 | 7 | 4.2 | **40 %** | 0.020 | 0.034 |
| 2.00 | 4 | 3.3 | 18 % | 0.006 | 0.012 |

Reproduce with `python -m motion_oracle experiment sprt-vs-fixed`.

Three honest observations about that table:

1. **The saving is 40–50 % across the range that matters.** Below Δ/σ ≈ 2 the
   sequential design roughly halves the run count. Above it, both approaches
   need so few runs that `n_min` dominates and there is nothing to save.

2. **The realised error rates are mostly *below* nominal.** Wald's boundaries
   ignore overshoot — the log-likelihood ratio jumps past a boundary rather than
   landing on it — which makes the test conservative. Conservative is safe, but
   it also means the test is leaving a little efficiency on the table.

3. **At Δ/σ = 0.40 the realised alpha is 0.069, above the nominal 0.05.** This
   is truncation: capping at `n_max = 60` forces decisions on inconclusive
   evidence. It is exactly why this project *measures* the operating
   characteristic instead of quoting the nominal rates. If a gate reports this,
   the remedies are to raise `n_max` or widen the indifference zone — not to
   quietly publish the nominal number.

## When it does *not* help: the measured result on this suite

The table above is a sweep over effect sizes. The honest question is what
happens on the gates this project actually uses, and the answer is not a
uniform win.

Measured on `odometry_distance_error_abs_pct` / `straight_1m`, 10 runs of the
golden build and 10 of the 3 % wheel-radius regression:

```
hypotheses  : good mean <= 0.9 %, bad mean >= 1.5 %
run-to-run  : sigma = 0.303 %   (effect size 1.98 sigma)

  fixed-n (textbook)     : 4 runs, every time
  SPRT, good build       : 4.1 runs on average   (-2 % vs fixed)
  SPRT, regressed build  : 4.2 runs on average   (-5 % vs fixed)
  realised error rates   : alpha = 0.004, beta = 0.000
```

**The sequential design saves nothing here**, and marginally loses, because
`n_min = 4` binds. At two sigma the gate is easy and four runs settle it either
way. That is a direct consequence of how the limits were set — three standard
deviations above the golden mean (see [characterisation.md](characterisation.md))
— which deliberately makes every gate well separated.

So why keep the sequential machinery? Because the comparison that matters in
practice is not against the textbook sample size. Nobody computes it; they pick
a round number. The same study measures what those numbers deliver:

```
  fixed  5 runs: false-reject 0.000, missed-regression 0.000  (power 1.000)
  fixed 10 runs: false-reject 0.000, missed-regression 0.000  (power 1.000)
  fixed 20 runs: false-reject 0.000, missed-regression 0.000  (power 1.000)
  fixed 30 runs: false-reject 0.000, missed-regression 0.000  (power 1.000)
```

Five runs already meets the error rates, so a habitual 30-run count spends 25
runs per release buying nothing — and a team that had instead settled on three
runs would have been silently underpowered on a harder gate, with no warning.
The sequential test reaches the same decision in 4.1 runs on average, **86 %
fewer than 30**, without anyone having to know in advance which fixed count was
the right one. That last clause is the real product: the run count stops being a
guess.

Two practical rules follow:

* **Below about 1.5 sigma, the sequential design is worth it on its own terms**
  — 40–50 % fewer runs than a correctly sized fixed-n test.
* **Above about 1.8 sigma it is not**, and `run --sequential` is then worth
  having only because it adapts automatically instead of relying on somebody
  having sized the test correctly.

`experiment sprt-vs-fixed` prints which of these applies to the gate it was
given, rather than leaving the reader to infer it.

## The worst case, stated

The SPRT's expected run count is lowest when the truth is far from the
indifference zone and highest *inside* it, where the data are least informative.
`compare_sprt_to_fixed` always reports `asn_worst` alongside the best case.
Quoting only the best case would be the statistical equivalent of publishing a
benchmark without its tail latency.

## Which interval answers which question

Three different intervals appear in the report and they mean different things.
Confusing them is the most common way a careful test report ends up claiming
something it has not shown.

| Interval | Answers | Behaviour as n grows |
|---|---|---|
| **CI on the mean** | where is the average error? | shrinks to zero |
| **One-sided upper bound** | could the mean be above the limit? | shrinks to zero |
| **95/95 tolerance bound** | below what value do 95 % of runs fall? | converges on the 95th percentile |

If the requirement is "no run shall exceed X", the tolerance bound is the right
instrument and a confidence interval on the mean materially overstates the
evidence. Both are reported so the difference is visible.

## Equivalence, not absence of evidence

A non-significant difference test is not evidence of equivalence. `tost_equivalence`
implements two one-sided tests, which *does* support the claim "the mean lies
inside these bounds". This is the right frame for a release gate: the burden of
proof belongs on showing the build is good, not on showing it is bad.

## Sigma, and where it comes from

The Gaussian SPRT needs a run-to-run standard deviation. In the intended
workflow it is a **design parameter**, measured once during golden-build
characterisation and fixed thereafter — that is what makes the error rates hold.

Two safeguards:

* When no sigma is supplied, the sample estimate is floored at 5 % of the
  indifference-zone width. An unlucky low estimate from five runs would
  otherwise make the test wildly overconfident and stop after three.
* `SequentialTTest` implements the **invariant sequential t-test** (Rushton),
  which uses the ratio of noncentral to central t densities on the scale-free
  statistic `t_n = sqrt(n) * mean / s`. It holds its error rates whatever the
  true sigma turns out to be, at the cost of stating the effect in units of
  sigma. `tests/test_stats.py` verifies this with a true sigma twice the design
  value.

## Caveats stated rather than hidden

* **Intervals under a sequential stopping rule are not exactly valid.** The
  stopping time and the data are dependent; stopping early on an accept biases
  the sample slightly low. The *decision* carries the guarantee, because that is
  what the SPRT controls and what the operating-characteristic study measures
  directly. The intervals are reported as effect sizes, computed over exactly the
  runs the decision consumed.
* **Truncation perturbs the error rates**, upward and in the unconservative
  direction. Measured, not assumed — see the table above.
* **Post-hoc analysis of a finished results directory** estimates sigma from the
  same runs the test then consumes, a mild look-ahead. The live `run --sequential`
  path does not have this property.

## Reproducing everything here

```bash
python -m motion_oracle experiment sprt-vs-fixed --runs 12 --trials 3000
python -m motion_oracle experiment sensitivity --fault-type wheel_radius --runs 10
python -m pytest tests/test_stats.py -v
```
