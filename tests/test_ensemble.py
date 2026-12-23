"""Unit tests for Section 7 weighted ensemble, total variance, calibration, and accept/reject."""

import math
import unittest

import numpy as np
from scipy.optimize import minimize

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.ensemble import (
    WeightedNGramEnsemble,
    accept_reject_metrics,
    bayes_accept_threshold,
    calibration_metrics,
    collect_component_probs,
    collect_top1_predictions,
    compare_step_vs_sequence,
    fit_weights_em,
    grid_search_weights,
    indicator_variance_decomposition,
    logsumexp,
    sequence_mixture_log_prob,
    step_mixture_sequence_log_prob,
    sweep_thresholds,
)
from probabilistic_lm.evaluation import evaluate_passages


class EnsembleTests(unittest.TestCase):
    def _toy_models(self):
        # Small 5-token vocab: 0=BOS, 1=EOS, 2=UNK, 3=a, 4=b.
        train = [[3, 4, 3, 4], [3, 3, 4], [4, 3, 4, 3]]
        m1 = NGramModel(1, 5, "bayesian", 0.5).fit(train)
        m2 = NGramModel(2, 5, "bayesian", 0.5).fit(train)
        m3 = NGramModel(3, 5, "bayesian", 0.5).fit(train)
        return [m1, m2, m3]

    def test_weighted_ensemble_probabilities_and_validation(self):
        models = self._toy_models()
        weights = [0.2, 0.3, 0.5]
        ens = WeightedNGramEnsemble(models, weights)

        probs = ens.predict_probs([3, 4])
        self.assertEqual(probs[0], 0.0)
        self.assertTrue(np.all(probs >= 0.0))
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=12)

        for tid in range(1, 5):
            expected = sum(w * m.prob(tid, [3, 4]) for w, m in zip(weights, models))
            self.assertAlmostEqual(ens.prob(tid, [3, 4]), expected, places=12)
            self.assertAlmostEqual(float(probs[tid]), expected, places=12)

        # Plugging into evaluate_passages works cleanly with order=3 context.
        res = evaluate_passages(ens, [[3, 4, 3]], include_eos=True)
        lp = step_mixture_sequence_log_prob(models, weights, [3, 4, 3], include_eos=True)
        self.assertAlmostEqual(res["token_level"]["nll"], -lp / 4.0, places=12)

        with self.assertRaises(ValueError):
            WeightedNGramEnsemble(models, [0.5, 0.5, 0.5])
        with self.assertRaises(ValueError):
            WeightedNGramEnsemble(models, [-0.1, 0.6, 0.5])

    def test_em_weights_match_scipy_convex_optimum_and_grid(self):
        # Synthetic likelihood matrix where interior optimum is strictly better than any corner.
        P = np.array([
            [0.70, 0.10, 0.20],
            [0.60, 0.25, 0.15],
            [0.10, 0.80, 0.10],
            [0.15, 0.70, 0.15],
            [0.05, 0.15, 0.85],
            [0.20, 0.20, 0.75],
            [0.10, 0.30, 0.60],
        ])
        w_em, nll_em = fit_weights_em(P)
        self.assertAlmostEqual(float(np.sum(w_em)), 1.0, places=12)
        self.assertTrue(np.all(w_em >= 0.0))

        # Cross-check EM against SciPy SLSQP minimizing exact mixture NLL on the simplex.
        res = minimize(
            lambda w: float(-np.mean(np.log(P @ w))),
            x0=np.array([1 / 3, 1 / 3, 1 / 3]),
            bounds=[(0.0, 1.0)] * 3,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            tol=1e-12,
        )
        np.testing.assert_allclose(w_em, res.x, atol=1e-5)
        self.assertAlmostEqual(nll_em, float(res.fun), places=10)

        # Coarse grid search must never beat exact EM optimum.
        w_grid, nll_grid, rows = grid_search_weights(P, step=0.05)
        self.assertEqual(len(rows), 231)  # (20 + 1) * (20 + 2) / 2
        self.assertAlmostEqual(float(np.sum(w_grid)), 1.0, places=12)
        self.assertLessEqual(nll_em, nll_grid + 1e-12)

        # Check collect_component_probs matches individual model.prob calls.
        models = self._toy_models()
        mat = collect_component_probs(models, [[3, 4]], include_eos=True)
        self.assertEqual(mat.shape, (3, 3))
        self.assertAlmostEqual(mat[1, 2], models[2].prob(4, [0, 0, 3]), places=12)

    def test_law_of_total_expectation_and_variance_by_hand(self):
        # Hand example: p = [0.2, 0.5, 0.8], w = [0.25, 0.50, 0.25].
        # E[X] = 0.25*0.2 + 0.5*0.5 + 0.25*0.8 = 0.50 -> Var(X) = 0.25.
        # Within: 0.25*0.16 + 0.5*0.25 + 0.25*0.16 = 0.205.
        # Between: 0.25*0.09 + 0.5*0.0 + 0.25*0.09 = 0.045.
        dec = indicator_variance_decomposition([0.2, 0.5, 0.8], [0.25, 0.50, 0.25])
        self.assertAlmostEqual(dec["mean"], 0.50, places=12)
        self.assertAlmostEqual(dec["total_var"], 0.25, places=12)
        self.assertAlmostEqual(dec["within_var"], 0.205, places=12)
        self.assertAlmostEqual(dec["between_var"], 0.045, places=12)
        self.assertAlmostEqual(dec["within_var"] + dec["between_var"], dec["total_var"], places=12)
        self.assertAlmostEqual(dec["between_share"], 0.045 / 0.25, places=12)

        # Identical component predictions -> zero between-model variance.
        agree = indicator_variance_decomposition([0.3, 0.3, 0.3], [0.2, 0.3, 0.5])
        self.assertAlmostEqual(agree["between_var"], 0.0, places=12)
        self.assertAlmostEqual(agree["within_var"], 0.21, places=12)

        # Deterministic components (0 or 1) -> zero within-model variance, 100% between-model.
        det = indicator_variance_decomposition([0.0, 1.0], [0.4, 0.6])
        self.assertAlmostEqual(det["within_var"], 0.0, places=12)
        self.assertAlmostEqual(det["between_var"], 0.24, places=12)
        self.assertAlmostEqual(det["between_share"], 1.0, places=12)

    def test_step_vs_sequence_selection_identity_and_multi_step_gap(self):
        models = self._toy_models()
        weights = [0.2, 0.3, 0.5]

        # logsumexp shift invariance.
        vals = [-1000.0, -1001.0, -1002.0]
        self.assertAlmostEqual(logsumexp(vals), -1000.0 + math.log(1.0 + math.exp(-1.0) + math.exp(-2.0)), places=12)

        # For a 1-token sequence (without EOS), step-level and sequence-level mixtures are identical.
        lp_step_1 = step_mixture_sequence_log_prob(models, weights, [3], include_eos=False)
        lp_seq_1, post_1, _ = sequence_mixture_log_prob(models, weights, [3], include_eos=False)
        self.assertAlmostEqual(lp_step_1, lp_seq_1, places=12)
        self.assertAlmostEqual(float(np.sum(post_1)), 1.0, places=12)

        # On a longer sequence, verify sequence mixture equals log(sum w_m * P_m(seq)) directly.
        passage = [3, 4, 3, 4]
        lp_seq, post, model_lps = sequence_mixture_log_prob(models, weights, passage, include_eos=True)
        hand_prob = sum(w * math.exp(lp) for w, lp in zip(weights, model_lps))
        self.assertAlmostEqual(lp_seq, math.log(hand_prob), places=12)
        self.assertAlmostEqual(float(np.sum(post)), 1.0, places=12)

        # Summary helper matches manual per-passage totals.
        comp = compare_step_vs_sequence(models, weights, [[3, 4], [4, 3, 4]], include_eos=True)
        self.assertEqual(comp["num_docs"], 2)
        self.assertEqual(comp["num_tokens"], 7)
        self.assertLessEqual(comp["oracle_tok_nll"], comp["seq_tok_nll"] + 1e-12)

    def test_calibration_and_bayes_accept_reject_by_hand(self):
        # 4 tokens strictly inside 2 bins (with 10 bins):
        # Bin [0.2, 0.3): confs [0.22, 0.28], hits [0, 1] -> mean_conf=0.25, mean_acc=0.50, gap=0.25 (weight 2/4)
        # Bin [0.8, 0.9): confs [0.82, 0.88], hits [1, 1] -> mean_conf=0.85, mean_acc=1.00, gap=0.15 (weight 2/4)
        confs = [0.22, 0.28, 0.82, 0.88]
        hits = [0.0, 1.0, 1.0, 1.0]
        cal = calibration_metrics(confs, hits, num_bins=10)
        self.assertEqual(cal["bins"][2]["count"], 2)
        self.assertEqual(cal["bins"][8]["count"], 2)
        self.assertAlmostEqual(cal["ece"], 0.5 * 0.25 + 0.5 * 0.15, places=12)
        self.assertAlmostEqual(cal["mce"], 0.25, places=12)
        self.assertAlmostEqual(cal["accuracy"], 0.75, places=12)

        # Perfectly calibrated predictions have ECE == MCE == 0.
        perf = calibration_metrics([0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75], [1, 0, 0, 0, 1, 1, 1, 0], num_bins=10)
        self.assertAlmostEqual(perf["ece"], 0.0, places=12)
        self.assertAlmostEqual(perf["mce"], 0.0, places=12)

        # Bayes threshold: C_err=1.0, C_rej=0.35 -> tau* = 0.65.
        tau_star = bayes_accept_threshold(1.0, 0.35)
        self.assertAlmostEqual(tau_star, 0.65, places=12)
        with self.assertRaises(ValueError):
            bayes_accept_threshold(1.0, 1.0)

        # On confs=[0.2, 0.3, 0.8, 0.9], hits=[0, 1, 1, 1] with tau=0.65:
        # accept [0.8, 0.9] (both right -> cost 0), reject [0.2, 0.3] (cost 0.35 each) -> mean cost = 0.70 / 4 = 0.175.
        ar = accept_reject_metrics(confs, hits, threshold=tau_star, cost_error=1.0, cost_reject=0.35)
        self.assertAlmostEqual(ar["coverage"], 0.5, places=12)
        self.assertAlmostEqual(ar["selective_acc"], 1.0, places=12)
        self.assertAlmostEqual(ar["expected_cost"], 0.175, places=12)

        # For a perfectly calibrated distribution, Bayes tau* minimizes exact expected cost.
        p_grid = np.linspace(0.05, 0.95, 19)
        cal_confs, cal_hits = [], []
        for p in p_grid:
            k = int(round(p * 20))
            cal_confs.extend([p] * 20)
            cal_hits.extend([1.0] * k + [0.0] * (20 - k))
        rows, best = sweep_thresholds(cal_confs, cal_hits, np.linspace(0.0, 1.0, 21), cost_error=1.0, cost_reject=0.35)
        at_star = accept_reject_metrics(cal_confs, cal_hits, tau_star, cost_error=1.0, cost_reject=0.35)
        self.assertAlmostEqual(at_star["expected_cost"], best["expected_cost"], places=12)

        # Smoke-check collect_top1_predictions on toy ensemble.
        models = self._toy_models()
        ens = WeightedNGramEnsemble(models, [0.2, 0.3, 0.5])
        c_arr, h_arr = collect_top1_predictions(ens, [[3, 4, 3]], include_eos=True, seed=42)
        self.assertEqual(len(c_arr), 4)
        self.assertTrue(np.all((c_arr > 0.0) & (c_arr <= 1.0)))
        self.assertTrue(np.all((h_arr == 0.0) | (h_arr == 1.0)))


if __name__ == "__main__":
    unittest.main()
