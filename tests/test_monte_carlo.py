"""Unit tests for Section 6 Monte Carlo, Importance Sampling, and gradient variance."""

from itertools import combinations, product
import unittest

import numpy as np
from scipy import stats

from probabilistic_lm import monte_carlo as mc
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel


def _toy_chain_prob(history):
    rows = {0: [0.6, 0.3, 0.1], 1: [0.2, 0.5, 0.3], 2: [0.1, 0.2, 0.7]}
    return np.array(rows[history[-1]] if history else [0.7, 0.2, 0.1])


class MonteCarloTests(unittest.TestCase):
    def test_importance_sampling_hand_and_scipy(self):
        p = np.array([0.7, 0.2, 0.1])
        q = np.array([0.2, 0.3, 0.5])
        f = np.array([0.0, 1.0, 5.0])
        w = p / q  # [3.5, 2/3, 0.2]

        true_mean = float(stats.rv_discrete(values=(f, p)).mean())
        self.assertAlmostEqual(true_mean, 0.7, places=12)

        is_rv = stats.rv_discrete(values=(w * f, q))
        expected_var = float(is_rv.var())
        self.assertAlmostEqual(float(is_rv.mean()), true_mean, places=12)
        self.assertAlmostEqual(expected_var, 43.0 / 300.0, places=12)

        est = mc.importance_sampling_estimate([1.0, 5.0], [2.0, 0.5])
        self.assertAlmostEqual(est, 2.25, places=12)

        rng = np.random.default_rng(42)
        n_samples = 400
        draws = rng.choice(3, size=(600, n_samples), p=q)
        ests = [mc.importance_sampling_estimate(f[d], w[d]) for d in draws]
        summary = mc.trial_summary(ests, true_mean)
        self.assertAlmostEqual(summary["mean"], true_mean, delta=0.01)
        self.assertAlmostEqual(summary["var"], expected_var / n_samples, delta=1e-4)

    def test_sequence_prob_and_model_sampling(self):
        # P(2) * P(1 | 2) = 0.1 * 0.2 = 0.02.
        p_true = mc.exact_sequence_prob(_toy_chain_prob, [], [2, 1])
        self.assertAlmostEqual(p_true, 0.02, places=12)

        rng = np.random.default_rng(7)
        seqs, weights = mc.sample_sequences_with_weights(
            _toy_chain_prob, [], length=2, num_samples=500, rng=rng
        )
        self.assertEqual(seqs.shape, (500, 2))
        np.testing.assert_allclose(weights, np.ones(500), atol=1e-12)

    def test_tilted_proposal_reduces_variance(self):
        target = [2, 1]
        p_true = mc.exact_sequence_prob(_toy_chain_prob, [], target)
        tilted = mc.make_tilted_proposal(_toy_chain_prob, target, tilt=0.4)
        q_target = mc.proposal_sequence_prob(tilted, [], target)
        self.assertAlmostEqual(q_target, (0.6 * 0.1 + 0.4) * (0.6 * 0.2 + 0.4), places=12)

        n_samples = 200
        var_mc = p_true * (1.0 - p_true) / n_samples
        var_tilted = (p_true ** 2) * (1.0 / q_target - 1.0) / n_samples
        self.assertLess(var_tilted, var_mc / 5.0)

        rng = np.random.default_rng(17)
        ests = []
        for _ in range(500):
            seqs, w = mc.sample_sequences_with_weights(
                _toy_chain_prob, [], length=2, num_samples=n_samples, rng=rng, proposal_fn=tilted
            )
            hits = np.all(seqs == target, axis=1).astype(float)
            ests.append(mc.importance_sampling_estimate(hits, w))
        summary = mc.trial_summary(ests, p_true)
        self.assertAlmostEqual(summary["mean"], p_true, delta=0.002)
        self.assertAlmostEqual(summary["var"], var_tilted, delta=var_tilted * 0.25)

    def test_temp_proposal_and_zero_prob_target(self):
        def p_with_zero(history):
            return np.array([0.0, 0.8, 0.2])

        temp_prop = mc.make_temp_proposal(p_with_zero, temperature=2.0)
        q_row = temp_prop((), 0)
        expected_q = np.array([0.0, np.sqrt(0.8), np.sqrt(0.2)])
        expected_q /= np.sum(expected_q)
        self.assertEqual(q_row[0], 0.0)
        np.testing.assert_allclose(q_row, expected_q, atol=1e-12)

        def p_fn(history):
            return np.array([0.0, 0.6, 0.4])

        def q_fn(history, step):
            return np.array([0.5, 0.25, 0.25])

        rng = np.random.default_rng(11)
        seqs, weights = mc.sample_sequences_with_weights(
            p_fn, [], length=2, num_samples=400, rng=rng, proposal_fn=q_fn
        )
        self.assertFalse(np.any(np.isnan(weights)))
        has_zero = np.any(seqs == 0, axis=1)
        self.assertTrue(np.any(has_zero))
        np.testing.assert_array_equal(weights[has_zero], 0.0)
        self.assertTrue(np.all(weights[~has_zero] > 0.0))

    def test_minibatch_gradient_exact_variance(self):
        rng = np.random.default_rng(123)
        model = SoftmaxBigramModel(vocab_size=4)
        model.W = rng.normal(0.0, 1.0, size=(4, 4))
        x = np.array([0, 0, 1, 1, 2, 3])
        y = np.array([1, 2, 0, 1, 3, 2])
        n = len(x)

        _, exact_grad = model.loss_and_grad(x, y)
        norms = mc.per_example_grad_norms(model, x, y)
        single_grads = [model.loss_and_grad(x[i : i + 1], y[i : i + 1])[1] for i in range(n)]
        for i, g_i in enumerate(single_grads):
            self.assertAlmostEqual(norms[i], float(np.linalg.norm(g_i)), places=12)

        full_grad = mc.minibatch_gradient(model, x, y, batch_size=n, rng=rng, replace=False)
        np.testing.assert_allclose(full_grad, exact_grad, atol=1e-12)
        self.assertEqual(
            mc.theoretical_minibatch_variance(norms, exact_grad, batch_size=n, replace=False), 0.0
        )
        with self.assertRaises(ValueError):
            mc.theoretical_minibatch_variance(norms, exact_grad, batch_size=n + 1, replace=False)

        wor_sq_errs = []
        for i, j in combinations(range(n), 2):
            g_pair = 0.5 * (single_grads[i] + single_grads[j])
            wor_sq_errs.append(float(np.sum((g_pair - exact_grad) ** 2)))
        wor_var = float(np.mean(wor_sq_errs))

        wr_sq_errs = []
        for i, j in product(range(n), repeat=2):
            g_pair = 0.5 * (single_grads[i] + single_grads[j])
            wr_sq_errs.append(float(np.sum((g_pair - exact_grad) ** 2)))
        wr_var = float(np.mean(wr_sq_errs))

        self.assertAlmostEqual(
            mc.theoretical_minibatch_variance(norms, exact_grad, batch_size=2, replace=False),
            wor_var,
            places=12,
        )
        self.assertAlmostEqual(
            mc.theoretical_minibatch_variance(norms, exact_grad, batch_size=2, replace=True),
            wr_var,
            places=12,
        )

        for replace, expected_var in [(True, wr_var), (False, wor_var)]:
            grads = []
            for _ in range(800):
                g_hat = mc.minibatch_gradient(
                    model, x, y, batch_size=2, rng=rng, replace=replace
                )
                grads.append(g_hat)
            self.assertLess(float(np.linalg.norm(np.mean(grads, axis=0) - exact_grad)), 0.04)
            emp_var = float(np.mean([np.sum((g - exact_grad) ** 2) for g in grads]))
            self.assertAlmostEqual(emp_var, expected_var, delta=expected_var * 0.15)

    def test_nonuniform_is_gradient_unbiased_and_optimal(self):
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
        norms = mc.per_example_grad_norms(model, x, y)
        q_opt = norms / np.sum(norms)
        q_bad = (1.0 / (norms ** 2)) / np.sum(1.0 / (norms ** 2))

        var_opt = mc.theoretical_is_grad_variance(norms, exact_grad, q_opt, batch_size=4)
        var_unif = mc.theoretical_minibatch_variance(norms, exact_grad, batch_size=4, replace=True)
        var_bad = mc.theoretical_is_grad_variance(norms, exact_grad, q_bad, batch_size=4)
        self.assertLess(var_opt, var_unif)
        self.assertLess(var_unif, var_bad)

        single_grads = [model.loss_and_grad(x[i : i + 1], y[i : i + 1])[1] for i in range(n)]
        expected_is = sum(q_opt[i] * (1.0 / (n * q_opt[i])) * single_grads[i] for i in range(n))
        expected_biased = sum(q_opt[i] * single_grads[i] for i in range(n))
        np.testing.assert_allclose(expected_is, exact_grad, atol=1e-12)
        np.testing.assert_allclose(
            mc.expected_biased_gradient(model, x, y, q_opt), expected_biased, atol=1e-12
        )
        self.assertGreater(float(np.linalg.norm(expected_biased - exact_grad)), 0.05)

        is_grads = []
        biased_grads = []
        for _ in range(800):
            is_grads.append(
                mc.weighted_gradient_estimate(model, x, y, q_opt, 4, rng, use_is_weights=True)
            )
            biased_grads.append(
                mc.weighted_gradient_estimate(model, x, y, q_opt, 4, rng, use_is_weights=False)
            )
        self.assertLess(float(np.linalg.norm(np.mean(is_grads, axis=0) - exact_grad)), 0.04)
        emp_var_is = float(np.mean([np.sum((g - exact_grad) ** 2) for g in is_grads]))
        self.assertAlmostEqual(emp_var_is, var_opt, delta=var_opt * 0.15)
        biased_err = float(np.linalg.norm(np.mean(biased_grads, axis=0) - expected_biased))
        self.assertLess(biased_err, 0.04)


if __name__ == "__main__":
    unittest.main()
