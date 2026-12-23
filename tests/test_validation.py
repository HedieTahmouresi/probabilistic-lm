"""Unit tests for Section 8 statistical validation module."""

import math
import unittest

import numpy as np
from scipy import stats

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.ensemble import WeightedNGramEnsemble
from probabilistic_lm.validation import (
    block_means,
    block_se_and_vif,
    bonferroni_correction,
    collect_passage_nlls,
    lag_autocorrelation,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_t_test,
    paired_test_power,
    required_blocks_for_power,
)


class ValidationTests(unittest.TestCase):
    def test_collect_passage_nlls_and_block_means_by_hand(self):
        train = [[3, 4, 3, 4], [3, 3, 4]]
        m1 = NGramModel(1, 5, "bayesian", 0.5).fit(train)
        m2 = NGramModel(2, 5, "bayesian", 0.5).fit(train)
        ens = WeightedNGramEnsemble([m1, m2], [0.4, 0.6])

        nlls = collect_passage_nlls(ens, [[3, 4]], include_eos=True)
        self.assertEqual(len(nlls), 1)
        expected = [
            -math.log(ens.prob(3, [0])),
            -math.log(ens.prob(4, [3])),
            -math.log(ens.prob(1, [4])),
        ]
        np.testing.assert_allclose(nlls[0], expected, atol=1e-12)

        # Zero-probability token under MLE produces +inf NLL.
        mle = NGramModel(1, 5, "mle").fit([[3, 4]])
        mle_nlls = collect_passage_nlls(mle, [[2]], include_eos=False)
        self.assertTrue(math.isinf(mle_nlls[0][0]))

        # Fixed-size block means drop any trailing partial block.
        np.testing.assert_allclose(block_means([1.0, 3.0, 2.0, 4.0, 99.0], 2), [2.0, 3.0])

    def test_paired_bootstrap_ci_pairing_weights_and_shared_alphas(self):
        a = np.array([1.5, 2.5, 3.5, 4.5, 5.5])
        b = a + 0.5  # Exact constant difference Delta = -0.5 on every block.
        rng = np.random.default_rng(42)

        # Identical losses -> zero difference and zero-width CI.
        same = paired_bootstrap_ci(a, a, num_resamples=200, rng=rng)
        self.assertEqual((same["diff"], same["ci_low"], same["ci_high"], same["se"]), (0.0, 0.0, 0.0, 0.0))

        # Constant paired difference -> pairing eliminates all block-to-block variance.
        shifted = paired_bootstrap_ci(a, b, num_resamples=200, rng=rng)
        self.assertAlmostEqual(shifted["diff"], -0.5, places=12)
        self.assertAlmostEqual(shifted["ci_low"], -0.5, places=12)
        self.assertAlmostEqual(shifted["ci_high"], -0.5, places=12)

        # Weighted ratio + nested extra_alphas from the same resample distribution.
        bonf_alpha = 0.05 / 12
        weighted = paired_bootstrap_ci(
            [1.0, 3.0, 2.0, 4.0],
            [2.0, 2.0, 3.0, 4.5],
            num_resamples=1000,
            alpha=0.05,
            weights=[3.0, 1.0, 2.0, 2.0],
            rng=rng,
            extra_alphas=(bonf_alpha,),
        )
        # Weighted diff: (3*(-1) + 1*(+1) + 2*(-1) + 2*(-0.5)) / 8 = -5 / 8 = -0.625.
        self.assertAlmostEqual(weighted["diff"], -0.625, places=12)
        b_lo, b_hi = weighted["extra_cis"][bonf_alpha]
        self.assertLessEqual(b_lo, weighted["ci_low"])
        self.assertLessEqual(weighted["ci_low"], weighted["diff"])
        self.assertLessEqual(weighted["diff"], weighted["ci_high"])
        self.assertLessEqual(weighted["ci_high"], b_hi)

    def test_paired_t_test_matches_hand_and_scipy(self):
        # Hand example: diffs = [-1, -2, -3, -2] -> mean = -2, sd = sqrt(2/3), se = sqrt(1/6), t = -sqrt(24).
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = np.array([2.0, 4.0, 6.0, 6.0])
        res = paired_t_test(a, b, alpha=0.05)
        ref = stats.ttest_rel(a, b)

        self.assertEqual(res["df"], 3)
        self.assertAlmostEqual(res["mean_diff"], -2.0, places=12)
        self.assertAlmostEqual(res["sd_diff"], math.sqrt(2.0 / 3.0), places=12)
        self.assertAlmostEqual(res["t_stat"], -math.sqrt(24.0), places=12)
        self.assertAlmostEqual(res["t_stat"], float(ref.statistic), places=12)
        self.assertAlmostEqual(res["p_value"], float(ref.pvalue), places=12)
        ci = ref.confidence_interval(confidence_level=0.95)
        self.assertAlmostEqual(res["ci_low"], float(ci.low), places=12)
        self.assertAlmostEqual(res["ci_high"], float(ci.high), places=12)

        # Edge cases: zero variance with zero or non-zero mean.
        zero = paired_t_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual((zero["t_stat"], zero["p_value"]), (0.0, 1.0))
        const = paired_t_test([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
        self.assertTrue(math.isinf(const["t_stat"]) and const["t_stat"] < 0)
        self.assertEqual(const["p_value"], 0.0)

    def test_bonferroni_power_and_sample_size(self):
        # Includes exact boundary tie p == alpha_adj (standard textbook p <= alpha_adj).
        bonf = bonferroni_correction([0.01, 0.05 / 3.0, 0.04, 0.40], alpha=0.05)
        self.assertAlmostEqual(bonf["alpha_adj"], 0.05 / 4.0, places=12)
        bonf_tie = bonferroni_correction([0.01, 0.05 / 3.0, 0.40], alpha=0.05)
        self.assertAlmostEqual(bonf_tie["alpha_adj"], 0.05 / 3.0, places=12)
        np.testing.assert_allclose(bonf_tie["p_adjusted"], [0.03, 0.05, 1.0], atol=1e-12)
        self.assertEqual(bonf_tie["reject"], [True, True, False])

        # Under H0 (effect = 0), two-sided power equals alpha.
        self.assertAlmostEqual(paired_test_power(0.0, 1.0, 100, alpha=0.05), 0.05, places=12)

        # Power increases with sample size and effect size.
        self.assertLess(paired_test_power(0.1, 1.0, 50, alpha=0.05), paired_test_power(0.1, 1.0, 200, alpha=0.05))

        # required_blocks_for_power hits target_power at n_req and stays below at n_req - 1.
        n_req = required_blocks_for_power(0.2, 1.0, target_power=0.80, alpha=0.05)
        self.assertGreaterEqual(paired_test_power(0.2, 1.0, n_req, alpha=0.05), 0.80)
        self.assertLess(paired_test_power(0.2, 1.0, n_req - 1, alpha=0.05), 0.80)

        # Cross-check normal-approx power against exact noncentral-t power (SciPy) at n=200
        # for both unadjusted alpha=0.05 and Bonferroni alpha=0.05/12.
        for alpha_test, delta, tol in [(0.05, 0.2, 0.005), (0.05 / 12, 0.25, 0.015)]:
            n_check, sd = 200, 1.0
            df = n_check - 1
            t_crit = float(stats.t.ppf(1.0 - alpha_test / 2.0, df))
            ncp = delta * math.sqrt(n_check) / sd
            power_nct = float(stats.nct.sf(t_crit, df, ncp) + stats.nct.cdf(-t_crit, df, ncp))
            power_ours = paired_test_power(delta, sd, n_check, alpha=alpha_test)
            self.assertAlmostEqual(power_ours, power_nct, delta=tol)
            self.assertGreater(power_ours, power_nct)

    def test_mcnemar_matches_hand_and_scipy(self):
        # 20 independent units: n11=5, n10=9, n01=1, n00=5 (m=10 discordant).
        a = [1] * 5 + [1] * 9 + [0] * 1 + [0] * 5
        b = [1] * 5 + [0] * 9 + [1] * 1 + [0] * 5

        res_cc = mcnemar_test(a, b, continuity=True)
        res_raw = mcnemar_test(a, b, continuity=False)

        self.assertEqual((res_cc["n11"], res_cc["n10"], res_cc["n01"], res_cc["n00"]), (5, 9, 1, 5))
        self.assertEqual(res_cc["n_discordant"], 10)
        # Hand exact binomial: 2 * (C(10,0) + C(10,1)) / 2^10 = 22 / 1024.
        self.assertAlmostEqual(res_cc["p_exact"], 22.0 / 1024.0, places=12)
        self.assertAlmostEqual(res_cc["p_exact"], float(stats.binomtest(9, 10, 0.5).pvalue), places=12)

        # Continuity-corrected chi2 = (8 - 1)^2 / 10 = 4.9; uncorrected = 8^2 / 10 = 6.4.
        self.assertAlmostEqual(res_cc["chi2"], 4.9, places=12)
        self.assertAlmostEqual(res_cc["p_chi2"], float(stats.chi2.sf(4.9, df=1)), places=12)
        self.assertAlmostEqual(res_raw["chi2"], 6.4, places=12)
        self.assertAlmostEqual(res_raw["p_chi2"], float(stats.chi2.sf(6.4, df=1)), places=12)

        # Larger discordant count cross-check (log-factorial stability).
        a_big = [1] * 260 + [0] * 200
        b_big = [0] * 260 + [1] * 200
        res_big = mcnemar_test(a_big, b_big, continuity=True)
        self.assertAlmostEqual(res_big["p_exact"], float(stats.binomtest(260, 460, 0.5).pvalue), places=10)
        self.assertAlmostEqual(res_big["p_chi2"], float(stats.chi2.sf(res_big["chi2"], df=1)), places=12)

        # Edge cases: zero discordant pairs and |n10 - n01| == 1 with continuity correction.
        tie = mcnemar_test([1, 0, 1], [1, 0, 1])
        self.assertEqual((tie["chi2"], tie["p_chi2"], tie["p_exact"]), (0.0, 1.0, 1.0))
        one_off = mcnemar_test([1, 1, 0], [0, 1, 1], continuity=True)
        self.assertEqual((one_off["chi2"], one_off["p_chi2"]), (0.0, 1.0))

    def test_dependence_diagnostics_iid_vs_ar1(self):
        self.assertEqual(lag_autocorrelation([3.0, 3.0, 3.0, 3.0], max_lag=2), [0.0, 0.0])
        with self.assertRaises(ValueError):
            lag_autocorrelation([1.0, 2.0, 3.0, 4.0], max_lag=4)
        with self.assertRaises(ValueError):
            lag_autocorrelation([1.0, 2.0, 3.0], max_lag=5)

        # Positive AR(1) correlation inflates block SE (VIF >> 1), whereas i.i.d. stays near 1.
        rng = np.random.default_rng(7)
        n = 4000
        iid = rng.normal(size=n)
        ar1 = np.empty(n)
        ar1[0] = rng.normal()
        for t in range(1, n):
            ar1[t] = 0.7 * ar1[t - 1] + rng.normal()

        rho_ar1 = lag_autocorrelation(ar1, max_lag=3)
        self.assertGreater(rho_ar1[0], 0.6)
        self.assertGreater(rho_ar1[0], rho_ar1[1])

        vif_iid = block_se_and_vif(iid, [1, 20])[-1]["vif"]
        vif_ar1 = block_se_and_vif(ar1, [1, 20])[-1]["vif"]
        self.assertLess(abs(vif_iid - 1.0), 0.35)
        self.assertGreater(vif_ar1, 3.0)


if __name__ == "__main__":
    unittest.main()
