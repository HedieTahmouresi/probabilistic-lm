"""Unit tests for decoding strategies, logit adapters, and brute-force counterexample."""

import math
import unittest

import numpy as np

from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.decoding import (
    beam_search_decode,
    brute_force_decode,
    build_counterexample_model,
    distinct_ngram_ratio,
    greedy_decode,
    logits_to_probs,
    make_logit_fn,
    pick_greedy_id,
    random_sample_decode,
    sample_decode,
    temperature_sample_decode,
    top_k_decode,
    top_k_probs,
    top_p_decode,
    top_p_probs,
)
from probabilistic_lm.softmax_bigram import SoftmaxBigramModel, softmax
from probabilistic_lm.tokenization import BOS_ID, EOS_ID, UNK_ID


class DecodingTests(unittest.TestCase):
    def test_logits_to_probs_temperature_and_masking(self):
        logits = np.array([-np.inf, 2.0, 1.0, 0.0])
        p_unit = logits_to_probs(logits, temperature=1.0)
        p_cold = logits_to_probs(logits, temperature=0.5)
        p_warm = logits_to_probs(logits, temperature=2.0)

        for p in (p_unit, p_cold, p_warm):
            self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
            self.assertEqual(p[0], 0.0)
            self.assertTrue(np.all(p >= 0.0))

        self.assertGreater(p_cold[1], p_unit[1])
        self.assertGreater(p_unit[1], p_warm[1])

    def test_top_k_and_top_p_by_hand(self):
        probs = np.array([0.50, 0.30, 0.15, 0.05])

        k2 = top_k_probs(probs, k=2)
        np.testing.assert_allclose(k2, [0.625, 0.375, 0.0, 0.0], atol=1e-12)

        # Even if top-1 alone exceeds p, keep top-1.
        p_small = top_p_probs(probs, p=0.40)
        np.testing.assert_allclose(p_small, [1.0, 0.0, 0.0, 0.0], atol=1e-12)

        # Cumulative sums are [0.50, 0.80, 0.95, 1.00], so p=0.75 keeps top-2.
        p_mid = top_p_probs(probs, p=0.75)
        np.testing.assert_allclose(p_mid, [0.625, 0.375, 0.0, 0.0], atol=1e-12)

        p_all = top_p_probs(probs, p=1.0)
        np.testing.assert_allclose(p_all, probs, atol=1e-12)

        # Float rounding: 0.7 + 0.2 = 0.8999999999999999 should still cut at token 2 for p=0.9.
        p_round = top_p_probs(np.array([0.7, 0.2, 0.1]), p=0.9)
        np.testing.assert_allclose(p_round, [7 / 9, 2 / 9, 0.0], atol=1e-12)

        # p=1.0 should keep even tiny nonzero tail probabilities.
        tiny = np.array([1.0 - 1e-15, 1e-15])
        np.testing.assert_allclose(top_p_probs(tiny, p=1.0), tiny, atol=1e-16)

    def test_make_logit_fn_matches_ngram_and_softmax_models(self):
        # NGramModel (Bayesian bigram on vocab size 5: BOS=0, EOS=1, UNK=2, A=3, B=4)
        ngram = NGramModel(order=2, vocab_size=5, estimator="bayesian", alpha=0.5)
        ngram.fit([[3, 4, 3], [3, 3, 4]])
        ngram_fn = make_logit_fn(ngram)
        for history in ([], [3], [4], [2]):  # [2] tests unseen context fallback
            probs_from_logits = softmax(ngram_fn(history))
            expected = ngram.predict_probs(history)
            np.testing.assert_allclose(probs_from_logits, expected, atol=1e-12)

        # SoftmaxBigramModel (raw W rows)
        sm = SoftmaxBigramModel(vocab_size=4)
        sm.W = np.array([
            [0.1, 1.2, -0.5, 0.3],
            [-0.4, 0.2, 0.9, -0.1],
            [0.5, -0.2, 0.1, 0.8],
            [0.0, 0.4, -0.3, 0.7],
        ])
        sm_fn = make_logit_fn(sm)
        for ctx in (0, 2, 3):
            for temp in (1.0, 0.5):
                got = logits_to_probs(sm_fn([ctx]), temperature=temp)
                expected = sm.predict_probs(ctx, temperature=temp)
                np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_brute_force_counterexample_hierarchy(self):
        model, tokens = build_counterexample_model()
        bf_seq, bf_log_p, all_results = brute_force_decode(model, prompt_ids=[], length=2)
        greedy_seq, greedy_log_p = greedy_decode(
            model, [], max_new_tokens=2, stop_on_eos=False, ban_bos=False, ban_unk=False
        )
        beam2_seq, beam2_log_p = beam_search_decode(
            model, [], max_new_tokens=2, beam_width=2, stop_on_eos=False, ban_bos=False, ban_unk=False
        )
        beam3_seq, beam3_log_p = beam_search_decode(
            model, [], max_new_tokens=2, beam_width=3, stop_on_eos=False, ban_bos=False, ban_unk=False
        )

        self.assertEqual(len(all_results), 9)
        self.assertAlmostEqual(sum(math.exp(lp) for _, lp in all_results), 1.0, places=12)

        self.assertEqual(greedy_seq, [0, 0])
        self.assertAlmostEqual(math.exp(greedy_log_p), 0.140, places=12)

        self.assertEqual(beam2_seq, [1, 0])
        self.assertAlmostEqual(math.exp(beam2_log_p), 0.175, places=12)

        self.assertEqual(beam3_seq, [2, 0])
        self.assertAlmostEqual(math.exp(beam3_log_p), 0.225, places=12)

        self.assertEqual(bf_seq, [2, 0])
        self.assertAlmostEqual(math.exp(bf_log_p), 0.225, places=12)
        self.assertEqual("".join(tokens[i] for i in bf_seq), "ca")
        self.assertLess(greedy_log_p, beam2_log_p)
        self.assertLess(beam2_log_p, bf_log_p)

    def test_eos_stopping_min_new_tokens_and_length_penalty(self):
        # Vocab: 0=BOS, 1=EOS, 2=UNK, 3=A, 4=B
        def tiny_logits(history):
            if not history or history[-1] == BOS_ID:
                # Slightly prefer EOS (0.42) over A (0.38); B=0.20, UNK/BOS very small.
                return np.log([0.0001, 0.42, 0.0099, 0.38, 0.19])
            if history[-1] == 3:
                # After A, almost certainly emit A again (high per-token prob).
                return np.log([0.0001, 0.01, 0.0099, 0.95, 0.03])
            return np.log([0.0001, 0.50, 0.0099, 0.25, 0.24])

        # Unconstrained greedy stops immediately at EOS.
        g_stop, _ = greedy_decode(tiny_logits, [BOS_ID], max_new_tokens=4, stop_on_eos=True)
        self.assertEqual(g_stop, [EOS_ID])

        # With min_new_tokens=4, EOS is blocked until step 4, and BOS/UNK never appear.
        g_fixed, _ = greedy_decode(
            tiny_logits, [BOS_ID], max_new_tokens=4, min_new_tokens=4, stop_on_eos=True
        )
        self.assertEqual(g_fixed, [3, 3, 3, 3])
        self.assertNotIn(BOS_ID, g_fixed)
        self.assertNotIn(UNK_ID, g_fixed)

        # Unnormalized beam prefers stopping early at [EOS] (log 0.42 = -0.8675),
        # while length_penalty=1.0 prefers continuing [A, A, A, A] (avg log P ≈ -0.281).
        b_short, _ = beam_search_decode(
            tiny_logits, [BOS_ID], max_new_tokens=4, beam_width=3, length_penalty=0.0
        )
        b_norm, _ = beam_search_decode(
            tiny_logits, [BOS_ID], max_new_tokens=4, beam_width=3, length_penalty=1.0
        )
        self.assertEqual(b_short, [EOS_ID])
        self.assertEqual(b_norm, [3, 3, 3, 3])

    def test_seeded_sampling_and_softmax_bigram_decoding(self):
        sm = SoftmaxBigramModel(vocab_size=5)
        sm.W = np.array([
            [-5.0, -2.0, -4.0, 2.0, 1.0],
            [-5.0, 0.0, -4.0, 0.5, 0.5],
            [-5.0, -1.0, -4.0, 1.0, 0.0],
            [-5.0, -1.5, -4.0, 0.5, 2.0],
            [-5.0, -1.5, -4.0, 2.0, 0.5],
        ])

        s1, lp1 = sample_decode(
            sm, [BOS_ID], max_new_tokens=8, temperature=0.8, top_k=2, seed=7, min_new_tokens=8
        )
        s2, lp2 = sample_decode(
            sm, [BOS_ID], max_new_tokens=8, temperature=0.8, top_k=2, seed=7, min_new_tokens=8
        )
        self.assertEqual(s1, s2)
        self.assertAlmostEqual(lp1, lp2, places=12)
        self.assertEqual(len(s1), 8)
        for tid in s1:
            self.assertNotIn(tid, (BOS_ID, EOS_ID, UNK_ID))

        # Smoke-test all thin wrappers and greedy/beam on SoftmaxBigramModel.
        g_seq, _ = greedy_decode(sm, [BOS_ID], max_new_tokens=6, min_new_tokens=6)
        b_seq, _ = beam_search_decode(sm, [BOS_ID], max_new_tokens=6, beam_width=2, min_new_tokens=6)
        r_seq, _ = random_sample_decode(sm, [BOS_ID], max_new_tokens=6, seed=1, min_new_tokens=6)
        t_seq, _ = temperature_sample_decode(
            sm, [BOS_ID], max_new_tokens=6, temperature=1.2, seed=1, min_new_tokens=6
        )
        k_seq, _ = top_k_decode(sm, [BOS_ID], max_new_tokens=6, k=2, seed=1, min_new_tokens=6)
        p_seq, _ = top_p_decode(sm, [BOS_ID], max_new_tokens=6, p=0.9, seed=1, min_new_tokens=6)
        for seq in (g_seq, b_seq, r_seq, t_seq, k_seq, p_seq):
            self.assertEqual(len(seq), 6)

    def test_distinct_ngram_ratio(self):
        self.assertAlmostEqual(distinct_ngram_ratio(["a", "a", "a", "a"], 1), 0.25)
        self.assertAlmostEqual(distinct_ngram_ratio(["a", "b", "a", "b"], 2), 2 / 3)
        self.assertEqual(distinct_ngram_ratio(["a"], 2), 0.0)

    def test_mle_zero_prob_decoding(self):
        # Vocab size 6: BOS=0, EOS=1, UNK=2, A=3, B=4, C=5.
        # After A (3), only B (4) and A (3) occur; UNK (2), C (5), and EOS (1) have prob 0.
        mle = NGramModel(order=2, vocab_size=6, estimator="mle")
        mle.fit([[3, 4, 3, 3, 4]])
        logit_fn = make_logit_fn(mle)

        logits = logit_fn([3])
        self.assertTrue(np.isneginf(logits[BOS_ID]))
        self.assertTrue(np.isneginf(logits[UNK_ID]))
        self.assertTrue(np.isneginf(logits[5]))

        probs = logits_to_probs(logits)
        expected = mle.predict_probs([3])
        np.testing.assert_allclose(probs, expected, atol=1e-12)
        self.assertEqual(probs[5], 0.0)

        # k larger than the number of nonzero tokens keeps zero-prob tokens at 0.
        k_probs = top_k_probs(probs, k=5)
        np.testing.assert_allclose(k_probs, expected, atol=1e-12)
        self.assertEqual(k_probs[5], 0.0)

        p_probs = top_p_probs(probs, p=0.95)
        self.assertAlmostEqual(float(p_probs.sum()), 1.0, places=12)
        self.assertEqual(p_probs[5], 0.0)

        # Beam width larger than nonzero count still decodes without selecting zero-prob tokens.
        seq, log_p = beam_search_decode(mle, [3], max_new_tokens=4, beam_width=5, min_new_tokens=4)
        self.assertEqual(len(seq), 4)
        self.assertTrue(math.isfinite(log_p))
        self.assertNotIn(5, seq)

    def test_beam_width_one_matches_greedy(self):
        ngram = NGramModel(order=2, vocab_size=5, estimator="bayesian", alpha=0.5)
        ngram.fit([[3, 4, 3, 4], [3, 3, 4]])

        sm = SoftmaxBigramModel(vocab_size=5)
        sm.W = np.array([
            [-5.0, -1.0, -4.0, 2.0, 1.0],
            [-5.0, 0.0, -4.0, 0.5, 0.5],
            [-5.0, -1.0, -4.0, 1.0, 0.0],
            [-5.0, 2.5, -4.0, 0.5, 2.0],
            [-5.0, -1.5, -4.0, 2.0, 0.5],
        ])

        for model in (ngram, sm):
            for min_new in (0, 6):
                g_seq, g_lp = greedy_decode(model, [BOS_ID], max_new_tokens=6, min_new_tokens=min_new)
                b_seq, b_lp = beam_search_decode(
                    model, [BOS_ID], max_new_tokens=6, beam_width=1, min_new_tokens=min_new
                )
                self.assertEqual(b_seq, g_seq)
                self.assertAlmostEqual(b_lp, g_lp, places=12)

    def test_pick_greedy_id_and_seeded_greedy_ties(self):
        tied = np.array([-np.inf, -1.0, -1.0, -2.0])
        self.assertEqual(pick_greedy_id(tied), 1)

        picks_a = [pick_greedy_id(tied, rng=np.random.default_rng(s)) for s in range(20)]
        picks_b = [pick_greedy_id(tied, rng=np.random.default_rng(s)) for s in range(20)]
        self.assertEqual(picks_a, picks_b)
        self.assertEqual(set(picks_a), {1, 2})

        unique = np.array([-np.inf, -2.0, -0.5, -1.0])
        self.assertEqual(pick_greedy_id(unique), 2)
        self.assertEqual(pick_greedy_id(unique, rng=np.random.default_rng(0)), 2)

        with self.assertRaises(ValueError):
            pick_greedy_id(np.array([-np.inf, -np.inf]))

        # Vocab size 5 (BOS=0, EOS=1, UNK=2, A=3, B=4): A and B have identical logits.
        def tied_logits(_history):
            return np.array([-5.0, -5.0, -5.0, 0.0, 0.0])

        det_seq, _ = greedy_decode(tied_logits, [BOS_ID], max_new_tokens=12, min_new_tokens=12)
        self.assertEqual(det_seq, [3] * 12)

        rand_a, lp_a = greedy_decode(
            tied_logits, [BOS_ID], max_new_tokens=12, min_new_tokens=12, seed=7
        )
        rand_b, lp_b = greedy_decode(
            tied_logits, [BOS_ID], max_new_tokens=12, min_new_tokens=12, seed=7
        )
        self.assertEqual(rand_a, rand_b)
        self.assertAlmostEqual(lp_a, lp_b, places=12)
        self.assertEqual(set(rand_a), {3, 4})


if __name__ == "__main__":
    unittest.main()
