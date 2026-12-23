"""Unit tests for Section 6 Monte Carlo, Importance Sampling, and gradient variance."""

from itertools import combinations, product
import unittest
import warnings

import numpy as np
from scipy import stats

from probabilistic_lm.evaluation import brier_score_step
from probabilistic_lm.monte_carlo import (
    effective_sample_size,
    exact_sequence_prob,
    importance_sampling_estimate,
    make_model_proposal,
    make_temp_proposal,
    make_tilted_proposal,
    minibatch_gradient,
    nonuniform_gradient_moments,
    per_example_grad_norms,
    proposal_sequence_prob,
    sample_sequences_with_weights,
    self_normalized_is_estimate,
    theoretical_grad_variance,
    trial_summary,
    weighted_gradient_estimate,
)
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel


def _toy_chain_prob(history):
    """Small 3-token Markov chain (tokens 0, 1, 2)."""
    if not history:
        return np.array([0.7, 0.2, 0.1])
    last = history[-1]
    if last == 0:
        return np.array([0.6, 0.3, 0.1])
    if last == 1:
        return np.array([0.2, 0.5, 0.3])
    return np.array([0.1, 0.2, 0.7])


class MonteCarloTests(unittest.TestCase):
    def test_importance_sampling_by_hand_and_scipy(self):
        # 3-state discrete distribution verified by hand and with scipy.stats.rv_discrete.
        p = np.array([0.7, 0.2, 0.1])
        q = np.array([0.2, 0.3, 0.5])
        f = np.array([0.0, 1.0, 5.0])
        w = p / q  # [3.5, 2/3, 0.2]

        true_mean = float(stats.rv_discrete(values=(f, p)).mean())
        self.assertAlmostEqual(true_mean, 0.7, places=12)

        # Single-sample IS random variable Y = w(X) * f(X) under X ~ q.
        wf = w * f  # [0.0, 2/3, 1.0]
        is_rv = stats.rv_discrete(values=(wf, q))
        expected_var = float(is_rv.var())
        self.assertAlmostEqual(float(is_rv.mean()), true_mean, places=12)
        self.assertAlmostEqual(expected_var, 43.0 / 300.0, places=12)

        # Hand-checked estimator and ESS helpers.
        self.assertAlmostEqual(importance_sampling_estimate([1.0, 5.0], [2.0, 0.5]), 2.25, places=12)
        self.assertAlmostEqual(self_normalized_is_estimate([1.0, 5.0], [2.0, 0.5]), 4.5 / 2.5, places=12)
        self.assertAlmostEqual(effective_sample_size([1.0, 1.0, 1.0, 1.0]), 4.0, places=12)
        self.assertAlmostEqual(effective_sample_size([5.0, 0.0, 0.0]), 1.0, places=12)
        self.assertAlmostEqual(effective_sample_size([2.0, 1.0, 1.0]), 16.0 / 6.0, places=12)

        # Empirical repeated IS trials match theoretical mean and variance.
        rng = np.random.default_rng(42)
        n_samples = 400
        draws = rng.choice(3, size=(600, n_samples), p=q)
        ests = [importance_sampling_estimate(f[d], w[d]) for d in draws]
        summary = trial_summary(ests, true_mean)
        self.assertAlmostEqual(summary["mean"], true_mean, delta=0.01)
        self.assertAlmostEqual(summary["var"], expected_var / n_samples, delta=1e-4)

        # Cross-check trial_summary moments against SciPy.
        self.assertAlmostEqual(summary["skewness"], float(stats.skew(ests)), places=12)
        self.assertAlmostEqual(summary["excess_kurtosis"], float(stats.kurtosis(ests, fisher=True)), places=12)

    def test_sequence_sampling_and_tilted_vs_temp_proposals(self):
        # Target sequence [2, 1]: P(2) * P(1 | 2) = 0.1 * 0.2 = 0.02.
        target = [2, 1]
        p_true = exact_sequence_prob(_toy_chain_prob, [], target)
        self.assertAlmostEqual(p_true, 0.02, places=12)

        # Model proposal q = p has all weights == 1 and ESS == N.
        rng = np.random.default_rng(7)
        seqs, weights = sample_sequences_with_weights(
            _toy_chain_prob, make_model_proposal(_toy_chain_prob), [], length=2, num_samples=500, rng=rng
        )
        np.testing.assert_allclose(weights, np.ones(500), atol=1e-12)
        self.assertAlmostEqual(effective_sample_size(weights), 500.0, places=12)

        # Tilted proposal puts more mass on [2, 1], reducing variance vs. naive MC.
        tilted = make_tilted_proposal(_toy_chain_prob, target, tilt=0.4)
        q_target = proposal_sequence_prob(tilted, [], target)
        self.assertAlmostEqual(q_target, (0.6 * 0.1 + 0.4) * (0.6 * 0.2 + 0.4), places=12)

        n_samples = 200
        var_mc = p_true * (1.0 - p_true) / n_samples
        var_tilted = (p_true ** 2) * (1.0 / q_target - 1.0) / n_samples
        self.assertLess(var_tilted, var_mc / 5.0)

        # Empirical tilted IS matches exact p_true and exact variance closely.
        ests = []
        for _ in range(500):
            s, w = sample_sequences_with_weights(_toy_chain_prob, tilted, [], length=2, num_samples=n_samples, rng=rng)
            hits = np.all(s == target, axis=1).astype(float)
            ests.append(importance_sampling_estimate(hits, w))
        summary = trial_summary(ests, p_true)
        self.assertAlmostEqual(summary["mean"], p_true, delta=0.002)
        self.assertAlmostEqual(summary["var"], var_tilted, delta=var_tilted * 0.25)

        # Temperature proposal matches p^(1/T) / sum(p^(1/T)) and preserves exact zeros.
        p_with_zero = np.array([0.0, 0.8, 0.2])
        temp_prop = make_temp_proposal(lambda history: p_with_zero, temperature=2.0)
        q_row = temp_prop((), 0)
        expected_q = np.array([0.0, np.sqrt(0.8), np.sqrt(0.2)])
        expected_q /= np.sum(expected_q)
        self.assertEqual(q_row[0], 0.0)
        np.testing.assert_allclose(q_row, expected_q, atol=1e-12)

    def test_zero_probability_target_and_proposal_boundaries(self):
        # Target gives token 0 zero probability, while proposal puts 0.5 on token 0.
        p_fn = lambda history: np.array([0.0, 0.6, 0.4])
        q_fn = lambda history, step: np.array([0.5, 0.25, 0.25])
        rng = np.random.default_rng(11)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            seqs, weights = sample_sequences_with_weights(p_fn, q_fn, [], length=2, num_samples=400, rng=rng)
        self.assertEqual(len(caught), 0)
        self.assertFalse(np.any(np.isnan(weights)))
        has_zero_tok = np.any(seqs == 0, axis=1)
        self.assertTrue(np.any(has_zero_tok))
        np.testing.assert_array_equal(weights[has_zero_tok], 0.0)
        self.assertTrue(np.all(weights[~has_zero_tok] > 0.0))

        # Proposal with leading zero [0.0, 0.5, 0.5] must never draw index 0.
        q_leading_zero = lambda history, step: np.array([0.0, 0.5, 0.5])
        seqs2, weights2 = sample_sequences_with_weights(p_fn, q_leading_zero, [], length=2, num_samples=500, rng=rng)
        self.assertFalse(np.any(seqs2 == 0))
        self.assertTrue(np.all(np.isfinite(weights2)))

    def test_gradient_norms_and_exact_minibatch_variance(self):
        rng = np.random.default_rng(123)
        model = SoftmaxBigramModel(vocab_size=4)
        model.W = rng.normal(0.0, 1.0, size=(4, 4))
        x = np.array([0, 0, 1, 1, 2, 3])
        y = np.array([1, 2, 0, 1, 3, 2])
        n = len(x)

        _, exact_grad = model.loss_and_grad(x, y)
        norms = per_example_grad_norms(model, x, y)

        # Each ||g_n||_F equals the Frobenius norm of single-pair grad AND sqrt(Brier).
        single_grads = []
        probs = model.predict_probs()
        for i in range(n):
            _, g_i = model.loss_and_grad(x[i : i + 1], y[i : i + 1])
            single_grads.append(g_i)
            self.assertAlmostEqual(norms[i], float(np.linalg.norm(g_i)), places=12)
            self.assertAlmostEqual(norms[i] ** 2, brier_score_step(probs[x[i]], int(y[i])), places=12)

        # Near-deterministic probabilities (p_y ~ 1 - 1e-8) must not cancel to 0.0.
        sharp_model = SoftmaxBigramModel(vocab_size=3)
        sharp_model.W = np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        sharp_norm = per_example_grad_norms(sharp_model, [0], [0])[0]
        p0 = sharp_model.predict_probs()[0]
        expected_sharp = float(np.linalg.norm(p0 - np.array([1.0, 0.0, 0.0])))
        self.assertGreater(sharp_norm, 1e-10)
        np.testing.assert_allclose(sharp_norm, expected_sharp, rtol=1e-12, atol=0.0)

        # Full without-replacement batch matches exact gradient with zero variance.
        full_batch_grad = minibatch_gradient(model, x, y, batch_size=n, rng=rng, replace=False)
        np.testing.assert_allclose(full_batch_grad, exact_grad, atol=1e-12)
        self.assertEqual(theoretical_grad_variance(norms, exact_grad, batch_size=n, replace=False), 0.0)
        with self.assertRaises(ValueError):
            theoretical_grad_variance(norms, exact_grad, batch_size=n + 1, replace=False)

        # Cross-check exact variance formulas by enumerating all subsets for B = 2.
        wor_errors = [
            float(np.sum((0.5 * (single_grads[i] + single_grads[j]) - exact_grad) ** 2))
            for i, j in combinations(range(n), 2)
        ]
        wr_errors = [
            float(np.sum((0.5 * (single_grads[i] + single_grads[j]) - exact_grad) ** 2))
            for i, j in product(range(n), repeat=2)
        ]
        self.assertAlmostEqual(
            theoretical_grad_variance(norms, exact_grad, batch_size=2, replace=False),
            float(np.mean(wor_errors)),
            places=12,
        )
        self.assertAlmostEqual(
            theoretical_grad_variance(norms, exact_grad, batch_size=2, replace=True),
            float(np.mean(wr_errors)),
            places=12,
        )

        # Empirical minibatch_gradient at B = 2 matches exact mean and variance (with list inputs too).
        x_list, y_list = x.tolist(), y.tolist()
        for replace, expected_var in [(True, float(np.mean(wr_errors))), (False, float(np.mean(wor_errors)))]:
            grads = [minibatch_gradient(model, x_list, y_list, batch_size=2, rng=rng, replace=replace) for _ in range(1500)]
            self.assertLess(float(np.linalg.norm(np.mean(grads, axis=0) - exact_grad)), 0.03)
            emp_var = float(np.mean([np.sum((g - exact_grad) ** 2) for g in grads]))
            self.assertAlmostEqual(emp_var, expected_var, delta=expected_var * 0.15)

    def test_nonuniform_is_gradient_unbiased_optimal_and_biased_contrast(self):
        rng = np.random.default_rng(99)
        model = SoftmaxBigramModel(vocab_size=4)
        model.W = np.array([
            [3.0, -1.0, -1.0, -1.0],
            [-1.0, 2.5, -1.0, -0.5],
            [0.0, 0.0, 0.0, 0.0],
            [-2.0, 0.0, 2.0, 0.0],
        ])
        x = np.array([0, 0, 1, 2, 3, 0])
        y = np.array([0, 3, 1, 2, 0, 0])
        n = len(x)

        _, exact_grad = model.loss_and_grad(x, y)
        norms = per_example_grad_norms(model, x, y)
        q_opt = norms / np.sum(norms)
        q_bad = (1.0 / norms) / np.sum(1.0 / norms)

        # Optimal IS variance < Uniform variance < Mismatched IS variance (by Cauchy-Schwarz).
        var_opt = theoretical_grad_variance(norms, exact_grad, batch_size=4, sample_probs=q_opt)
        var_unif = theoretical_grad_variance(norms, exact_grad, batch_size=4, replace=True)
        var_bad = theoretical_grad_variance(norms, exact_grad, batch_size=4, sample_probs=q_bad)
        self.assertLess(var_opt, var_unif)
        self.assertLess(var_unif, var_bad)
        with self.assertRaises(ValueError):
            theoretical_grad_variance(norms, exact_grad, batch_size=4, sample_probs=q_opt, replace=False)

        # Verify exact single-sample expectation and nonuniform_gradient_moments helper.
        single_grads = [model.loss_and_grad(x[i : i + 1], y[i : i + 1])[1] for i in range(n)]
        expected_is = sum(q_opt[i] * (1.0 / (n * q_opt[i])) * single_grads[i] for i in range(n))
        expected_biased = sum(q_opt[i] * single_grads[i] for i in range(n))
        np.testing.assert_allclose(expected_is, exact_grad, atol=1e-12)
        self.assertGreater(float(np.linalg.norm(expected_biased - exact_grad)), 0.05)

        is_var, is_bias_sq = nonuniform_gradient_moments(model, x, y, q_opt, exact_grad, batch_size=4, use_is_weights=True)
        self.assertAlmostEqual(is_var, var_opt, places=12)
        self.assertEqual(is_bias_sq, 0.0)

        b_var, b_bias_sq = nonuniform_gradient_moments(model, x, y, q_opt, exact_grad, batch_size=4, use_is_weights=False)
        hand_bias_sq = float(np.sum((expected_biased - exact_grad) ** 2))
        hand_single_var = sum(q_opt[i] * float(np.sum((single_grads[i] - expected_biased) ** 2)) for i in range(n))
        self.assertAlmostEqual(b_bias_sq, hand_bias_sq, places=12)
        self.assertAlmostEqual(b_var, hand_single_var / 4.0, places=12)

        # Empirical check on weighted_gradient_estimate for IS vs. unweighted.
        is_grads = [weighted_gradient_estimate(model, x, y, q_opt, batch_size=4, rng=rng, use_is_weights=True) for _ in range(1500)]
        biased_grads = [weighted_gradient_estimate(model, x, y, q_opt, batch_size=4, rng=rng, use_is_weights=False) for _ in range(1500)]

        mean_is = np.mean(is_grads, axis=0)
        mean_biased = np.mean(biased_grads, axis=0)
        emp_var_is = float(np.mean([np.sum((g - exact_grad) ** 2) for g in is_grads]))

        self.assertLess(float(np.linalg.norm(mean_is - exact_grad)), 0.03)
        self.assertAlmostEqual(emp_var_is, var_opt, delta=var_opt * 0.15)
        self.assertLess(float(np.linalg.norm(mean_biased - expected_biased)), 0.03)


if __name__ == "__main__":
    unittest.main()
