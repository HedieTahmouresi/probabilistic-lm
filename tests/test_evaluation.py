"""Unit tests for Section 5 evaluation metrics, BPB guard, and TF vs. AR context shift."""

import math
import unittest

import numpy as np
from scipy.spatial.distance import jensenshannon

from probabilistic_lm.context_shift import (
    compare_tf_vs_ar,
    jensen_shannon,
    rollout_mode,
    total_variation,
)
from probabilistic_lm.count_models import NGramModel
from probabilistic_lm.evaluation import (
    bits_per_byte,
    brier_score_step,
    cross_entropy_from_prob,
    evaluate_passages,
    is_lossless,
    make_prob_fn,
    nll_from_prob,
    perplexity,
    top_k_accuracy_step,
)
from probabilistic_lm.softmax_bigram import (
    SoftmaxBigramModel,
    bigram_count_matrix,
    extract_bigram_pairs,
)
from probabilistic_lm.tokenization import BOS_ID, UNK_ID, Vocabulary, tokenize_chars


class EvaluationTests(unittest.TestCase):
    def test_nll_cross_entropy_perplexity_and_brier_by_hand(self):
        probs = np.array([0.1, 0.2, 0.7])
        target = 1

        nll = nll_from_prob(probs[target])
        ce = cross_entropy_from_prob(probs[target])
        self.assertAlmostEqual(nll, -math.log(0.2), places=12)
        self.assertAlmostEqual(ce, nll / math.log(2.0), places=12)
        self.assertAlmostEqual(perplexity(nll), 5.0, places=12)
        self.assertAlmostEqual(perplexity(nll), 2.0 ** ce, places=12)

        # Zero probability edge case.
        self.assertTrue(math.isinf(nll_from_prob(0.0)))
        self.assertTrue(math.isinf(cross_entropy_from_prob(0.0)))
        self.assertTrue(math.isinf(perplexity(math.inf)))

        # Brier score matches explicit sum_j (p_j - y_j)^2.
        one_hot = np.array([0.0, 1.0, 0.0])
        expected_brier = float(np.sum((probs - one_hot) ** 2))
        self.assertAlmostEqual(brier_score_step(probs, target), expected_brier, places=12)

        # Boundary values: perfect = 0, uniform = 1 - 1/V, confident wrong = 2.
        self.assertAlmostEqual(brier_score_step([0.0, 1.0, 0.0], 1), 0.0, places=12)
        self.assertAlmostEqual(brier_score_step([1 / 3, 1 / 3, 1 / 3], 0), 2 / 3, places=12)
        self.assertAlmostEqual(brier_score_step([1.0, 0.0, 0.0], 1), 2.0, places=12)

        # Expected Top-k credit under uniform random tie-breaking (works on lists and arrays).
        tied = [0.1, 0.3, 0.3, 0.3]
        self.assertEqual(top_k_accuracy_step(tied, 0, 2), 0.0)
        for tid in (1, 2, 3):
            self.assertAlmostEqual(top_k_accuracy_step(tied, tid, 1), 1 / 3, places=12)
            self.assertAlmostEqual(top_k_accuracy_step(tied, tid, 2), 2 / 3, places=12)
            self.assertEqual(top_k_accuracy_step(tied, tid, 3), 1.0)

    def test_top_k_uniform_distribution_is_order_invariant(self):
        # Uniform distribution over V tokens scores k / V regardless of token ID ordering.
        v = 10
        uniform = np.full(v, 1.0 / v)
        for k in (1, 3, 5, 10):
            for tid in range(v):
                self.assertAlmostEqual(top_k_accuracy_step(uniform, tid, k), k / v, places=12)

        # Unseen NGramModel context (P(BOS)=0, uniform over 1..V-1) scores k / (V - 1).
        def unseen_probs(_history):
            p = np.zeros(8)
            p[1:] = 1.0 / 7.0
            return p

        passages = [[3, 4, 5, 6, 7]]
        res = evaluate_passages(unseen_probs, passages, top_k=5, include_eos=True)
        self.assertAlmostEqual(res["token_level"]["top1_acc"], 1 / 7, places=12)
        self.assertAlmostEqual(res["token_level"]["topk_acc"], 5 / 7, places=12)

        summary, _ = rollout_mode(unseen_probs, passages, prompt_len=2, horizon=3, mode="random", top_k=5, seed=7)
        self.assertAlmostEqual(summary["overall_true_top1"], 1 / 7, places=12)
        self.assertAlmostEqual(summary["overall_true_topk"], 5 / 7, places=12)

    def test_doc_vs_token_averages_and_jensen_inequality(self):
        # Vocab indices: 0=BOS, 1=EOS, 2=UNK, 3=a, 4=b
        def toy_probs(history):
            last = history[-1] if history else BOS_ID
            if last == 4:
                return np.array([0.0, 0.9, 0.0, 0.05, 0.05])
            return np.array([0.0, 0.1, 0.0, 0.8, 0.1])

        # Doc 1 (short, surprising): [4] -> predicts 4 from BOS (p=0.1), then EOS from 4 (p=0.9)
        # Doc 2 (longer, easy): [3, 3, 3, 3] -> predicts 3 four times (p=0.8), then EOS (p=0.1)
        passages = [[4], [3, 3, 3, 3]]
        res = evaluate_passages(toy_probs, passages, top_k=2, include_eos=True)

        doc1_nll = (-math.log(0.1) - math.log(0.9)) / 2
        doc2_nll = (4 * (-math.log(0.8)) - math.log(0.1)) / 5
        expected_token_nll = (2 * doc1_nll + 5 * doc2_nll) / 7
        expected_doc_nll = (doc1_nll + doc2_nll) / 2

        self.assertAlmostEqual(res["token_level"]["nll"], expected_token_nll, places=12)
        self.assertAlmostEqual(res["doc_level"]["nll"], expected_doc_nll, places=12)
        self.assertNotAlmostEqual(res["token_level"]["nll"], res["doc_level"]["nll"], places=4)
        self.assertAlmostEqual(res["doc_level"]["perplexity"], math.exp(expected_doc_nll), places=12)

        # Strict Jensen's inequality: arithmetic mean of doc PPLs > exp(mean doc NLL).
        self.assertGreater(res["doc_level"]["perplexity_arith_mean"], res["doc_level"]["perplexity"])

    def test_bpb_lossless_and_unk_rejection(self):
        # Multi-byte UTF-8 check: "é" is 1 char but 2 UTF-8 bytes.
        raw_passages = ["aé"]
        vocab = Vocabulary.from_passages([tokenize_chars(p) for p in raw_passages])
        enc = [vocab.encode(tokenize_chars(p)) for p in raw_passages]

        self.assertEqual(bits_per_byte(6.0, raw_passages, enc, vocab), 6.0 / 3.0)

        def uniform_probs(_history):
            p = np.zeros(len(vocab))
            p[1:] = 1.0 / (len(vocab) - 1)
            return p

        res = evaluate_passages(uniform_probs, enc, raw_passages=raw_passages, vocab=vocab, require_bpb=True)
        # 2 chars + 1 EOS = 3 steps, each -log2(1/4) = 2 bits -> 6 bits / 3 UTF-8 bytes = 2.0 BPB.
        self.assertTrue(res["bpb_valid"])
        self.assertAlmostEqual(res["token_level"]["bpb"], 2.0, places=12)
        self.assertAlmostEqual(res["doc_level"]["bpb"], 2.0, places=12)

        # UNK passage must be rejected when require_bpb=True, and flagged invalid otherwise.
        unk_raw = ["a?"]
        unk_enc = [vocab.encode(tokenize_chars(p)) for p in unk_raw]
        self.assertIn(UNK_ID, unk_enc[0])
        with self.assertRaises(ValueError):
            bits_per_byte(4.0, unk_raw, unk_enc, vocab)
        with self.assertRaises(ValueError):
            evaluate_passages(uniform_probs, unk_enc, raw_passages=unk_raw, vocab=vocab, require_bpb=True)

        soft_res = evaluate_passages(uniform_probs, unk_enc, raw_passages=unk_raw, vocab=vocab, require_bpb=False)
        self.assertFalse(soft_res["bpb_valid"])
        self.assertIsNone(soft_res["token_level"]["bpb"])
        self.assertIsNone(soft_res["doc_level"]["bpb"])
        self.assertEqual(soft_res["unk_tokens"], 1)

        # Mismatched decode or missing vocab must also be rejected.
        self.assertFalse(is_lossless(enc, raw_passages, vocab=None))
        with self.assertRaises(ValueError):
            evaluate_passages(uniform_probs, enc, raw_passages=["aa"], vocab=vocab, require_bpb=True)

    def test_make_prob_fn_matches_ngram_and_softmax_models(self):
        raw = ["ab", "ba", "aa"]
        vocab = Vocabulary.from_passages([tokenize_chars(p) for p in raw])
        enc = [vocab.encode(tokenize_chars(p)) for p in raw]

        ngram = NGramModel(order=2, vocab_size=len(vocab), estimator="bayesian", alpha=0.5).fit(enc)
        prob_fn = make_prob_fn(ngram)
        p = prob_fn([enc[0][0]])
        self.assertEqual(len(p), len(vocab))
        self.assertEqual(p[BOS_ID], 0.0)
        self.assertTrue(np.all(p >= 0.0))
        self.assertAlmostEqual(float(np.sum(p)), 1.0, places=12)

        eval_ngram = evaluate_passages(ngram, enc, include_eos=True)
        total_steps = sum(len(x) + 1 for x in enc)
        expected_nll = -sum(ngram.sequence_log_prob(x, include_eos=True) for x in enc) / total_steps
        self.assertAlmostEqual(eval_ngram["token_level"]["nll"], expected_nll, places=12)

        xs, ys = extract_bigram_pairs(enc)
        counts = bigram_count_matrix(xs, ys, len(vocab))
        sm = SoftmaxBigramModel(len(vocab))
        sm.fit_gd(counts, lr=1.0, num_steps=20)
        eval_sm = evaluate_passages(sm, enc, include_eos=True)
        self.assertAlmostEqual(eval_sm["token_level"]["nll"], sm.evaluate_nll(xs, ys), places=12)

    def test_zero_prob_mle_and_empty_input_guards(self):
        vocab = Vocabulary.from_passages([tokenize_chars("ab")])
        train_enc = [vocab.encode(tokenize_chars("ab"))]
        eval_enc = [vocab.encode(tokenize_chars("aa"))]

        mle = NGramModel(order=2, vocab_size=len(vocab), estimator="mle").fit(train_enc)
        res = evaluate_passages(mle, eval_enc, top_k=2, include_eos=True)

        # P(a|BOS)=1, then P(a|a)=0 and P(EOS|a)=0 -> inf loss, finite accuracy and Brier.
        self.assertTrue(math.isinf(res["token_level"]["nll"]))
        self.assertTrue(math.isinf(res["token_level"]["cross_entropy"]))
        self.assertTrue(math.isinf(res["token_level"]["perplexity"]))
        self.assertAlmostEqual(res["token_level"]["top1_acc"], 1 / 3, places=12)
        self.assertAlmostEqual(res["token_level"]["topk_acc"], 0.5, places=12)
        self.assertAlmostEqual(res["token_level"]["brier"], 4 / 3, places=12)

        with self.assertRaises(ValueError):
            evaluate_passages(mle, [])
        with self.assertRaises(ValueError):
            evaluate_passages(mle, [[]])
        with self.assertRaises(ValueError):
            bits_per_byte(1.0, [""], [[]], vocab)
        with self.assertRaises(ValueError):
            bits_per_byte(1.0, ["ab"], train_enc, None)

    def test_cross_section_bos_and_target_count_consistency(self):
        raw = ["ab", "ba", "aba"]
        vocab = Vocabulary.from_passages([tokenize_chars(p) for p in raw])
        enc = [vocab.encode(tokenize_chars(p)) for p in raw]
        expected_targets = sum(len(p) + 1 for p in enc)

        ngram = NGramModel(order=2, vocab_size=len(vocab), estimator="bayesian", alpha=0.5).fit(enc)
        xs, ys = extract_bigram_pairs(enc)
        counts = bigram_count_matrix(xs, ys, len(vocab))
        sm = SoftmaxBigramModel(len(vocab))
        sm.fit_gd(counts, lr=1.0, num_steps=15)

        p_ng = make_prob_fn(ngram)([enc[0][0]])
        p_sm = make_prob_fn(sm)([enc[0][0]])
        for dist in (p_ng, p_sm):
            self.assertEqual(len(dist), len(vocab))
            self.assertTrue(np.all(dist >= 0.0))
            self.assertAlmostEqual(float(np.sum(dist)), 1.0, places=12)
        self.assertEqual(p_ng[BOS_ID], 0.0)
        self.assertGreaterEqual(p_sm[BOS_ID], 0.0)

        eval_ng = evaluate_passages(ngram, enc, include_eos=True)
        eval_sm = evaluate_passages(sm, enc, include_eos=True)
        self.assertEqual(len(ys), expected_targets)
        self.assertEqual(eval_ng["num_tokens"], expected_targets)
        self.assertEqual(eval_sm["num_tokens"], expected_targets)

        ng_nll = -sum(ngram.sequence_log_prob(p, include_eos=True) for p in enc) / expected_targets
        self.assertAlmostEqual(eval_ng["token_level"]["nll"], ng_nll, places=12)
        self.assertAlmostEqual(eval_sm["token_level"]["nll"], sm.evaluate_nll(xs, ys), places=12)

    def test_tf_vs_ar_step0_equality_and_unigram_invariance(self):
        # Distance metrics by hand and cross-checked against SciPy (note jensenshannon returns sqrt(JSD)).
        p = {"a": 1, "b": 1}
        q = {"a": 1, "c": 1}
        self.assertAlmostEqual(total_variation(p, p), 0.0, places=12)
        self.assertAlmostEqual(total_variation(p, q), 0.5, places=12)
        self.assertAlmostEqual(jensen_shannon(p, p), 0.0, places=12)
        self.assertAlmostEqual(jensen_shannon(p, q), 0.5, places=12)
        self.assertAlmostEqual(jensen_shannon({"a": 1}, {"b": 1}), 1.0, places=12)

        scipy_jsd = float(jensenshannon([0.5, 0.5, 0.0], [0.5, 0.0, 0.5], base=2) ** 2)
        self.assertAlmostEqual(jensen_shannon(p, q), scipy_jsd, places=12)
        p2 = {"a": 3, "b": 1}
        q2 = {"a": 1, "b": 1, "c": 2}
        scipy_jsd2 = float(jensenshannon([0.75, 0.25, 0.0], [0.25, 0.25, 0.5], base=2) ** 2)
        self.assertAlmostEqual(jensen_shannon(p2, q2), scipy_jsd2, places=12)

        raw = ["ababa", "babaa", "abbba"]
        vocab = Vocabulary.from_passages([tokenize_chars(p) for p in raw])
        enc = [vocab.encode(tokenize_chars(p)) for p in raw]

        # On a bigram, TF and all AR modes share the exact same prompt context at step 0.
        bigram = NGramModel(order=2, vocab_size=len(vocab), estimator="bayesian", alpha=0.5).fit(enc)
        bi_res = compare_tf_vs_ar(bigram, enc, prompt_len=2, horizon=3, seed=7)
        tf_step = bi_res["modes"]["tf"]["per_step"]
        for mode in ("greedy", "random", "top_p"):
            ar_step = bi_res["modes"][mode]["per_step"]
            self.assertAlmostEqual(ar_step["true_nll"][0], tf_step["true_nll"][0], places=12)
            self.assertAlmostEqual(ar_step["true_top1"][0], tf_step["true_top1"][0], places=12)
            self.assertAlmostEqual(ar_step["true_brier"][0], tf_step["true_brier"][0], places=12)
            self.assertAlmostEqual(ar_step["unseen_rate"][0], tf_step["unseen_rate"][0], places=12)

        # On a unigram, context is always empty so TF and AR agree at every step with zero shift.
        unigram = NGramModel(order=1, vocab_size=len(vocab), estimator="bayesian", alpha=0.5).fit(enc)
        uni_res = compare_tf_vs_ar(unigram, enc, prompt_len=2, horizon=3, seed=7)
        uni_tf = uni_res["modes"]["tf"]["per_step"]["true_nll"]
        for mode in ("greedy", "random", "top_p"):
            mode_res = uni_res["modes"][mode]
            np.testing.assert_allclose(mode_res["per_step"]["true_nll"], uni_tf, atol=1e-12)
            self.assertAlmostEqual(mode_res["tv_vs_tf"], 0.0, places=12)
            self.assertAlmostEqual(mode_res["jsd_bits_vs_tf"], 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
