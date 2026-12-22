import math
import unittest

import numpy as np

from probabilistic_lm.softmax_bigram import (
    SoftmaxBigramModel,
    bigram_count_matrix,
    extract_bigram_pairs,
    full_hessian,
    log_softmax,
    mle_transition_matrix,
    numerical_gradient,
    row_hessian,
    softmax,
)


class SoftmaxBigramTests(unittest.TestCase):
    def test_softmax_properties_and_shift_invariance(self):
        z = np.array([1.2, -0.5, 3.0, 0.7])
        p = softmax(z)

        # Independent plain-Python reference (no shifting needed for small logits).
        exp_ref = [math.exp(val) for val in z]
        total_ref = sum(exp_ref)
        p_ref = [val / total_ref for val in exp_ref]
        log_p_ref = [math.log(val) for val in p_ref]

        self.assertTrue(np.all(p >= 0.0))
        self.assertAlmostEqual(float(np.sum(p)), 1.0, places=12)
        np.testing.assert_allclose(p, p_ref, atol=1e-12)
        np.testing.assert_allclose(log_softmax(z), log_p_ref, atol=1e-12)

        # Shift-invariance: softmax(z) == softmax(z - c) even for extreme shifts.
        for shift in (1e6, -1e6, 50.0):
            np.testing.assert_allclose(softmax(z - shift), p, atol=1e-12)

        # 2D batch check (row 2 has large offsets that would overflow naive exp).
        z_2d = np.array([[0.0, 1.0, 2.0], [1000.0, 1001.0, 999.0]])
        p_2d = softmax(z_2d)
        np.testing.assert_allclose(p_2d.sum(axis=1), np.ones(2), atol=1e-12)
        np.testing.assert_allclose(p_2d[0], softmax([0.0, 1.0, 2.0]), atol=1e-12)
        np.testing.assert_allclose(p_2d[1], softmax([1.0, 2.0, 0.0]), atol=1e-12)

        # Temperature scaling: small T sharpens, large T flattens toward uniform 1/V.
        p_cold = softmax(z, temperature=0.1)
        p_hot = softmax(z, temperature=100.0)
        self.assertGreater(p_cold[np.argmax(z)], p[np.argmax(z)])
        np.testing.assert_allclose(p_hot, np.full_like(z, 1.0 / len(z)), atol=0.02)

    def test_pairwise_and_count_matrix_loss_grad_match(self):
        passages = [[3, 2, 3, 2], [2, 3]]
        x, y = extract_bigram_pairs(passages)
        v = 4
        counts = bigram_count_matrix(x, y, vocab_size=v)

        rng = np.random.default_rng(7)
        model = SoftmaxBigramModel(v)
        model.W = rng.normal(0.0, 0.5, size=(v, v))

        for eps in (0.0, 0.1):
            for temp in (1.0, 1.7):
                loss_p, grad_p = model.loss_and_grad(x, y, label_smoothing=eps, temperature=temp)
                loss_c, grad_c = model.loss_and_grad_from_counts(
                    counts, label_smoothing=eps, temperature=temp
                )
                self.assertAlmostEqual(loss_p, loss_c, places=12)
                np.testing.assert_allclose(grad_p, grad_c, atol=1e-12)

    def test_analytical_gradient_matches_numerical(self):
        v = 4
        x = np.array([0, 1, 2, 3, 1, 2, 0, 3])
        y = np.array([1, 2, 3, 1, 0, 1, 2, 2])
        rng = np.random.default_rng(12)
        w0 = rng.normal(0.0, 0.6, size=(v, v))

        for eps in (0.0, 0.1):
            for temp in (1.0, 1.5):
                model = SoftmaxBigramModel(v)
                model.W = w0.copy()
                _, ana_grad = model.loss_and_grad(x, y, label_smoothing=eps, temperature=temp)

                def loss_fn(w_mat):
                    tmp = SoftmaxBigramModel(v)
                    tmp.W = w_mat
                    loss_val, _ = tmp.loss_and_grad(x, y, label_smoothing=eps, temperature=temp)
                    return loss_val

                num_grad = numerical_gradient(loss_fn, w0, eps=1e-5)
                np.testing.assert_allclose(ana_grad, num_grad, atol=1e-7)

    def test_hessian_psd_nullspace_and_finite_diff(self):
        v = 4
        x = np.array([0, 1, 2, 3, 1, 2, 1, 0])
        y = np.array([1, 2, 3, 1, 2, 0, 1, 3])
        counts = bigram_count_matrix(x, y, vocab_size=v)
        rng = np.random.default_rng(3)
        w0 = rng.normal(0.0, 0.5, size=(v, v))

        # Single-row Hessian checks
        h_row = row_hessian(w0[1], weight=0.5)
        np.testing.assert_allclose(h_row, h_row.T, atol=1e-12)
        eigvals_row = np.linalg.eigvalsh(h_row)
        self.assertTrue(np.all(eigvals_row >= -1e-12))
        np.testing.assert_allclose(h_row @ np.ones(v), np.zeros(v), atol=1e-12)

        # Full block-diagonal Hessian checks
        h_full = full_hessian(w0, counts)
        np.testing.assert_allclose(h_full, h_full.T, atol=1e-12)
        eigvals_full = np.linalg.eigvalsh(h_full)
        self.assertTrue(np.all(eigvals_full >= -1e-12))

        # Compare analytical Hessian against finite-difference Jacobian of the gradient.
        eps = 1e-6
        h_fd = np.zeros_like(h_full)
        for idx in range(v * v):
            i, j = divmod(idx, v)
            w_plus = w0.copy()
            w_plus[i, j] += eps
            w_minus = w0.copy()
            w_minus[i, j] -= eps

            m_plus = SoftmaxBigramModel(v)
            m_plus.W = w_plus
            _, g_plus = m_plus.loss_and_grad_from_counts(counts)

            m_minus = SoftmaxBigramModel(v)
            m_minus.W = w_minus
            _, g_minus = m_minus.loss_and_grad_from_counts(counts)

            h_fd[:, idx] = ((g_plus - g_minus) / (2.0 * eps)).ravel()

        np.testing.assert_allclose(h_full, h_fd, atol=1e-6)

    def test_gd_and_sgd_converge_to_mle_on_synthetic_data(self):
        # All 16 transitions occur at least once so exact MLE has finite logits.
        counts = np.array([
            [5.0, 2.0, 1.0, 2.0],
            [1.0, 6.0, 2.0, 1.0],
            [3.0, 1.0, 4.0, 2.0],
            [2.0, 3.0, 1.0, 4.0],
        ])
        p_mle, seen = mle_transition_matrix(counts)
        self.assertTrue(np.all(seen))

        # Full-batch GD converges to exact empirical MLE.
        gd_model = SoftmaxBigramModel(vocab_size=4)
        history = gd_model.fit_gd(counts, lr=15.0, num_steps=400, record_every=100)
        self.assertEqual(set(history[0].keys()), {"epoch", "steps", "train_loss", "train_nll"})
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
        self.assertAlmostEqual(history[-1]["train_loss"], history[-1]["train_nll"], places=12)
        np.testing.assert_allclose(gd_model.predict_probs(), p_mle, atol=1e-4)

        # Mini-batch SGD decreases loss toward MLE on expanded (x, y) pairs.
        xs = []
        ys = []
        for i in range(4):
            for j in range(4):
                c = int(counts[i, j])
                xs.extend([i] * c)
                ys.extend([j] * c)
        x = np.array(xs, dtype=np.int64)
        y = np.array(ys, dtype=np.int64)

        sgd_model = SoftmaxBigramModel(vocab_size=4)
        sgd_hist = sgd_model.fit_sgd(x, y, lr=1.0, epochs=60, batch_size=8, seed=42)
        self.assertEqual(set(sgd_hist[0].keys()), set(history[0].keys()))
        self.assertLess(sgd_hist[-1]["train_nll"], sgd_hist[0]["train_nll"])
        np.testing.assert_allclose(sgd_model.predict_probs(), p_mle, atol=0.08)

    def test_label_smoothing_converges_to_smoothed_target_with_zero_counts(self):
        counts = np.array([
            [5.0, 0.0, 0.0],
            [0.0, 4.0, 1.0],
            [2.0, 0.0, 3.0],
        ])
        eps = 0.1
        v = 3
        p_mle, _ = mle_transition_matrix(counts)
        expected = (1.0 - eps) * p_mle + eps / v

        model = SoftmaxBigramModel(vocab_size=v)
        gd_hist = model.fit_gd(counts, lr=10.0, num_steps=500, label_smoothing=eps, record_every=500)
        np.testing.assert_allclose(model.predict_probs(), expected, atol=1e-4)
        self.assertTrue(np.all(np.isfinite(model.W)))
        self.assertLess(np.max(np.abs(model.W)), 10.0)
        self.assertNotAlmostEqual(gd_hist[-1]["train_loss"], gd_hist[-1]["train_nll"], places=3)

        # Check SGD smoothed train_loss matches loss_and_grad directly.
        x = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
        y = np.array([0, 0, 1, 2, 0, 2], dtype=np.int64)
        sgd_model = SoftmaxBigramModel(vocab_size=v)
        sgd_hist = sgd_model.fit_sgd(x, y, lr=0.5, epochs=3, batch_size=3, seed=42, label_smoothing=eps)
        expected_loss, _ = sgd_model.loss_and_grad(x, y, label_smoothing=eps)
        self.assertAlmostEqual(sgd_hist[-1]["train_loss"], expected_loss, places=12)

    def test_unseen_context_row_behavior(self):
        # Context row 2 never occurs as a left token (row_total == 0).
        counts = np.array([
            [3.0, 1.0, 0.0, 0.0],
            [0.0, 2.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 3.0],
        ])
        v = 4

        p_mle, seen_mask = mle_transition_matrix(counts)
        self.assertFalse(seen_mask[2])
        self.assertTrue(all(seen_mask[[0, 1, 3]]))
        np.testing.assert_array_equal(p_mle[2], np.zeros(v))

        model = SoftmaxBigramModel(vocab_size=v)
        for eps in (0.0, 0.1):
            _, grad = model.loss_and_grad_from_counts(counts, label_smoothing=eps)
            np.testing.assert_array_equal(grad[2], np.zeros(v))

        model.fit_gd(counts, lr=5.0, num_steps=50, label_smoothing=0.05)
        np.testing.assert_array_equal(model.W[2], np.zeros(v))
        np.testing.assert_allclose(model.predict_probs(2), np.full(v, 1.0 / v), atol=1e-12)

        h_full = full_hessian(model.W, counts)
        unseen_block = h_full[2 * v : 3 * v, 2 * v : 3 * v]
        np.testing.assert_array_equal(unseen_block, np.zeros((v, v)))
        self.assertTrue(np.all(np.linalg.eigvalsh(h_full) >= -1e-12))


if __name__ == "__main__":
    unittest.main()
