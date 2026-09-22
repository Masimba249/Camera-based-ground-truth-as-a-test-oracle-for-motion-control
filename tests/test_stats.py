"""Confidence intervals, sequential tests and the acceptance gate.

The important tests here are the *calibration* ones: a test procedure that
claims a 5 % false-reject rate has to actually deliver one. Those run a few
thousand Monte Carlo trials with a fixed seed, which costs a second or two and
is the only way to know the guarantees are real rather than nominal.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from motion_oracle.config import AcceptanceConfig, MetricLimit
from motion_oracle.stats.acceptance import evaluate_build, evaluate_metric
from motion_oracle.stats.intervals import (bootstrap_ci, mean_ci_t,
                                           one_sided_upper_bound,
                                           tolerance_upper_bound, tost_equivalence)
from motion_oracle.stats.power import (compare_sprt_to_fixed, fixed_n_for_mean_test,
                                       power_at_effect, smallest_detectable_effect)
from motion_oracle.stats.sprt import (BernoulliSPRT, GaussianSPRT, SequentialTTest,
                                      SprtBoundaries, SprtDecision)


class TestIntervals:
    def test_t_interval_covers_the_truth_at_the_stated_rate(self):
        """The property that makes a confidence interval mean anything."""
        rng = np.random.default_rng(0)
        covered = sum(mean_ci_t(rng.normal(5.0, 2.0, 8), 0.95).contains(5.0)
                      for _ in range(3000))
        assert 0.93 < covered / 3000 < 0.97

    def test_one_sided_bound_is_tighter_than_the_two_sided_upper_end(self):
        data = np.random.default_rng(1).normal(3.0, 0.5, 10)
        assert one_sided_upper_bound(data, 0.95).high < mean_ci_t(data, 0.95).high

    def test_a_single_run_supports_no_interval(self):
        result = mean_ci_t([2.0])
        assert not math.isfinite(result.low) and not math.isfinite(result.high)
        assert "single run" in result.note

    def test_bootstrap_interval_is_reasonable(self):
        data = np.random.default_rng(2).normal(4.0, 1.0, 30)
        ci = bootstrap_ci(data, 0.95, n_resamples=2000)
        assert ci.low < 4.0 < ci.high
        assert ci.high - ci.low < 1.2

    def test_tolerance_bound_covers_the_percentile_not_the_mean(self):
        """A 95/95 bound must sit near the 95th percentile, well above the mean."""
        rng = np.random.default_rng(3)
        data = rng.normal(2.0, 0.5, 40)
        tol = tolerance_upper_bound(data, 0.95, 0.95)
        assert tol.high > 2.0 + 1.6 * 0.5
        assert tol.high > one_sided_upper_bound(data, 0.95).high

    def test_tolerance_bound_does_not_collapse_with_more_runs(self):
        """Unlike a CI on the mean, it converges on the percentile, not the mean."""
        rng = np.random.default_rng(4)
        small = tolerance_upper_bound(rng.normal(2.0, 0.5, 10), 0.95, 0.95).high
        large = tolerance_upper_bound(rng.normal(2.0, 0.5, 400), 0.95, 0.95).high
        assert large > 2.0 + 1.3 * 0.5
        assert large < small                  # less conservative, not collapsed

    def test_tost_declares_equivalence_only_when_earned(self):
        rng = np.random.default_rng(5)
        tight = tost_equivalence(rng.normal(1.0, 0.1, 20), 0.0, 3.0)
        assert tight.equivalent and tight.p_value < 0.05
        wide = tost_equivalence(rng.normal(1.0, 3.0, 5), 0.0, 3.0)
        assert not wide.equivalent


class TestSprtBoundaries:
    def test_boundaries_bracket_zero(self):
        b = SprtBoundaries(0.05, 0.10)
        assert b.lower < 0.0 < b.upper
        assert b.upper == pytest.approx(math.log(0.90 / 0.05))
        assert b.lower == pytest.approx(math.log(0.10 / 0.95))

    def test_invalid_rates_are_rejected(self):
        with pytest.raises(ValueError):
            SprtBoundaries(0.0, 0.1)
        with pytest.raises(ValueError):
            SprtBoundaries(0.6, 0.5)

    def test_classification(self):
        b = SprtBoundaries(0.05, 0.10)
        assert b.classify(b.upper + 1) is SprtDecision.REJECT
        assert b.classify(b.lower - 1) is SprtDecision.ACCEPT
        assert b.classify(0.0) is SprtDecision.CONTINUE


class TestGaussianSprt:
    def test_clear_cases_decide_quickly(self):
        rng = np.random.default_rng(6)
        good = GaussianSPRT(2.0, 3.0, 0.4, n_min=3, n_max=40).run(rng.normal(1.5, 0.4, 40))
        assert good.accepted and good.n <= 6
        bad = GaussianSPRT(2.0, 3.0, 0.4, n_min=3, n_max=40).run(rng.normal(3.6, 0.4, 40))
        assert bad.rejected and bad.n <= 6

    def test_minimum_run_count_is_respected(self):
        test = GaussianSPRT(2.0, 3.0, 0.4, n_min=6, n_max=40)
        result = test.run(np.full(40, 0.0))
        assert result.n >= 6

    def test_truncation_forces_a_decision(self):
        """A release gate cannot be allowed to run forever."""
        rng = np.random.default_rng(7)
        # Dead in the middle of the indifference zone: never conclusive.
        result = GaussianSPRT(2.0, 3.0, 1.5, n_min=3, n_max=12).run(
            rng.normal(2.5, 1.5, 12))
        assert result.decision.is_final
        assert result.truncated and result.n == 12

    def test_boundary_lines_are_in_metric_units(self):
        test = GaussianSPRT(2.0, 3.0, 0.5)
        runs, accept, reject = test.boundary_lines(10)
        assert len(runs) == len(accept) == len(reject) == 10
        assert np.all(reject > accept)

    def test_rejects_an_empty_indifference_zone(self):
        with pytest.raises(ValueError, match="indifference"):
            GaussianSPRT(3.0, 3.0, 0.5)

    def test_non_finite_observations_are_refused(self):
        with pytest.raises(ValueError):
            GaussianSPRT(2.0, 3.0, 0.5).update(float("nan"))


class TestSprtCalibration:
    """Does the procedure actually deliver the error rates it promises?"""

    def test_realised_error_rates_match_nominal(self):
        result = compare_sprt_to_fixed(0.0, 1.0, 1.0, alpha=0.05, beta=0.10,
                                       n_min=3, n_max=60, n_trials=3000, n_grid=9)
        assert result.realised_alpha <= 0.07
        assert result.realised_beta <= 0.12

    def test_sequential_beats_fixed_n_on_run_count(self):
        """The claim the whole design rests on."""
        result = compare_sprt_to_fixed(0.0, 1.0, 1.0, alpha=0.05, beta=0.10,
                                       n_min=3, n_max=60, n_trials=2000, n_grid=9)
        assert result.asn_at_mu0 < result.fixed_n
        assert result.saving_at_mu0 > 0.25
        # The worst case sits inside the indifference zone, where data are least
        # informative - reporting only the best case would be misleading.
        assert result.asn_worst >= result.asn_at_mu0

    def test_tight_truncation_inflates_alpha(self):
        """Documents the cost of capping the run count too aggressively."""
        loose = compare_sprt_to_fixed(0.0, 0.6, 1.0, n_min=3, n_max=80,
                                      n_trials=1500, n_grid=5)
        tight = compare_sprt_to_fixed(0.0, 0.6, 1.0, n_min=3, n_max=12,
                                      n_trials=1500, n_grid=5)
        assert tight.realised_alpha > loose.realised_alpha


class TestSequentialTTest:
    def test_controls_error_rates_without_knowing_sigma(self):
        """The point of the invariant test: sigma can be wrong and it still holds."""
        rng = np.random.default_rng(8)
        accepts = 0
        trials = 600
        for _ in range(trials):
            # True sigma is 2x the pilot value the test was designed with.
            data = rng.normal(0.0, 2.0, 50)
            test = SequentialTTest.from_limits(0.0, 1.0, 1.0, alpha=0.05, beta=0.10,
                                               n_min=4, n_max=50)
            if test.run(data).accepted:
                accepts += 1
        # Under H0 the test should mostly accept, despite the sigma mismatch.
        assert accepts / trials > 0.85

    def test_detects_a_large_effect(self):
        rng = np.random.default_rng(9)
        result = SequentialTTest.from_limits(0.0, 1.0, 1.0, n_min=4, n_max=50).run(
            rng.normal(2.0, 1.0, 50))
        assert result.rejected


class TestBernoulliSprt:
    def test_a_clean_run_of_passes_accepts(self):
        result = BernoulliSPRT(0.05, 0.25, n_min=3, n_max=80).run(np.zeros(80))
        assert result.accepted

    def test_a_run_of_failures_rejects(self):
        result = BernoulliSPRT(0.05, 0.25, n_min=3, n_max=80).run(np.ones(80))
        assert result.rejected and result.n <= 6

    def test_rejects_invalid_rates(self):
        with pytest.raises(ValueError):
            BernoulliSPRT(0.0, 0.5)


class TestFixedNBaseline:
    def test_sample_size_grows_as_the_effect_shrinks(self):
        big = fixed_n_for_mean_test(0.0, 2.0, 1.0)
        small = fixed_n_for_mean_test(0.0, 0.5, 1.0)
        assert small > big > 1

    def test_sample_size_and_detectable_effect_are_consistent(self):
        n = fixed_n_for_mean_test(0.0, 1.0, 1.0, 0.05, 0.10)
        assert smallest_detectable_effect(1.0, n, 0.05, 0.10) == pytest.approx(1.0, rel=0.15)

    def test_power_rises_with_effect_size(self):
        assert power_at_effect(0.2, 1.0, 10) < power_at_effect(1.5, 1.0, 10)
        assert power_at_effect(3.0, 1.0, 10) > 0.95


class TestAcceptance:
    @staticmethod
    def _config(**kwargs) -> AcceptanceConfig:
        cfg = AcceptanceConfig(alpha=0.05, beta=0.10, n_min=3, n_max=30,
                               bootstrap_resamples=500)
        cfg.limits = {"err_cm": MetricLimit(limit=3.0, indifference=1.0, unit="cm")}
        for key, value in kwargs.items():
            setattr(cfg, key, value)
        return cfg

    def test_a_good_metric_is_accepted(self):
        rng = np.random.default_rng(10)
        verdict = evaluate_metric("err_cm", rng.normal(1.0, 0.3, 20),
                                  self._config().limits["err_cm"], self._config())
        assert verdict.decision == "accept"

    def test_a_bad_metric_is_rejected(self):
        rng = np.random.default_rng(11)
        verdict = evaluate_metric("err_cm", rng.normal(3.6, 0.3, 20),
                                  self._config().limits["err_cm"], self._config())
        assert verdict.decision == "reject"

    def test_the_sequential_test_uses_fewer_runs_than_were_available(self):
        rng = np.random.default_rng(12)
        verdict = evaluate_metric("err_cm", rng.normal(0.8, 0.25, 30),
                                  self._config().limits["err_cm"], self._config())
        assert verdict.n_runs < verdict.n_available
        assert verdict.runs_saved > 0

    def test_statistics_use_only_the_runs_the_decision_consumed(self):
        """Reported effect sizes must come from the data the decision used.

        Otherwise the report describes a sample the sequential test never saw.
        """
        rng = np.random.default_rng(13)
        values = list(rng.normal(0.8, 0.2, 25))
        cfg = self._config()
        verdict = evaluate_metric("err_cm", values, cfg.limits["err_cm"], cfg,
                                  sigma=0.25)
        assert verdict.n_runs < verdict.n_available
        assert verdict.mean == pytest.approx(float(np.mean(values[:verdict.n_runs])))
        assert verdict.mean != pytest.approx(float(np.mean(values)))

    def test_no_data_is_inconclusive_not_a_pass(self):
        verdict = evaluate_metric("err_cm", [], self._config().limits["err_cm"],
                                  self._config())
        assert verdict.decision == "inconclusive"
        assert "no valid runs" in verdict.note

    def test_a_lower_bound_metric_works_in_the_other_direction(self):
        cfg = self._config()
        cfg.limits = {"margin": MetricLimit(limit=2.0, indifference=1.0,
                                            direction="lower")}
        rng = np.random.default_rng(14)
        good = evaluate_metric("margin", rng.normal(5.0, 0.3, 20),
                               cfg.limits["margin"], cfg)
        bad = evaluate_metric("margin", rng.normal(1.4, 0.3, 20),
                              cfg.limits["margin"], cfg)
        assert good.decision == "accept"
        assert bad.decision == "reject"

    def test_one_failing_metric_fails_the_build(self):
        rng = np.random.default_rng(15)
        cfg = self._config()
        cfg.limits["other_cm"] = MetricLimit(limit=3.0, indifference=1.0, unit="cm")
        verdict = evaluate_build({"err_cm": rng.normal(1.0, 0.2, 20),
                                  "other_cm": rng.normal(3.8, 0.2, 20)},
                                 cfg, "rc-1")
        assert verdict.decision == "reject"
        assert [m.metric for m in verdict.failures] == ["other_cm"]

    def test_multiplicity_correction_tightens_each_gate(self):
        cfg = self._config()
        cfg.limits["b_cm"] = MetricLimit(limit=3.0, indifference=1.0)
        cfg.limits["c_cm"] = MetricLimit(limit=3.0, indifference=1.0)
        rng = np.random.default_rng(16)
        series = {k: rng.normal(1.0, 0.2, 20) for k in cfg.limits}
        corrected = evaluate_build(series, cfg, "x", correct_multiplicity=True)
        plain = evaluate_build(series, cfg, "x", correct_multiplicity=False)
        assert corrected.metrics[0].alpha_used < plain.metrics[0].alpha_used
        assert any("Bonferroni" in n for n in corrected.notes)

    def test_conservative_truncation_rejects_the_unproven(self):
        """An inconclusive build should be shippable or not, by policy, not luck."""
        # Observations just below the midpoint of the indifference zone, with a
        # sigma large enough that the walk never reaches either boundary.
        values = [2.4] * 8
        default = self._config(n_max=8)
        strict = self._config(n_max=8, truncation_rule="conservative")

        lenient = evaluate_metric("err_cm", values, default.limits["err_cm"],
                                  default, sigma=5.0)
        assert lenient.sprt.truncated and lenient.decision == "accept"

        verdict = evaluate_metric("err_cm", values, strict.limits["err_cm"],
                                  strict, sigma=5.0)
        assert verdict.sprt.truncated and verdict.decision == "reject"
