"""Trainable V x V Softmax bigram language model."""

import numpy as np

from probabilistic_lm.tokenization import add_boundaries


def extract_bigram_pairs(encoded_passages):
    """Build (context_id, target_id) arrays from encoded passages with BOS/EOS boundaries."""
    xs = []
    ys = []
    for passage in encoded_passages:
        seq = add_boundaries(passage, order=2)
        if len(seq) < 2:
            continue
        xs.extend(seq[:-1])
        ys.extend(seq[1:])
    return np.array(xs, dtype=np.int64), np.array(ys, dtype=np.int64)


def bigram_count_matrix(x, y, vocab_size):
    """Aggregate (context_id, target_id) pairs into a V x V count matrix."""
    counts = np.zeros((vocab_size, vocab_size), dtype=float)
    np.add.at(counts, (x, y), 1.0)
    return counts


def softmax(logits, temperature=1.0):
    """Compute numerically stable softmax along the last axis."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = np.asarray(logits, dtype=float) / temperature
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def log_softmax(logits, temperature=1.0):
    """Compute numerically stable log-softmax along the last axis."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = np.asarray(logits, dtype=float) / temperature
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


class SoftmaxBigramModel:
    """Bigram model parameterized by a V x V logit matrix W."""

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.W = np.zeros((vocab_size, vocab_size), dtype=float)

    def predict_probs(self, context_id=None, temperature=1.0):
        """Return next-token probabilities for one context row or all V rows."""
        if context_id is not None:
            return softmax(self.W[context_id], temperature=temperature)
        return softmax(self.W, temperature=temperature)

    def loss_and_grad(self, x, y, label_smoothing=0.0, temperature=1.0):
        """Compute cross-entropy loss and analytical gradient from raw (x, y) pairs."""
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError("label_smoothing must be in [0, 1)")
        x = np.asarray(x, dtype=np.int64)
        y = np.asarray(y, dtype=np.int64)
        n = len(x)
        v = self.vocab_size
        eps = label_smoothing

        log_p = log_softmax(self.W[x], temperature=temperature)
        p = np.exp(log_p)

        # Smoothed target: q_n(j) = (1 - eps) * 1[j == y_n] + eps / V
        q = np.full_like(p, eps / v)
        q[np.arange(n), y] += 1.0 - eps

        loss = float(-np.sum(q * log_p) / n)
        diff = (p - q) / (n * temperature)

        grad = np.zeros_like(self.W)
        np.add.at(grad, x, diff)
        return loss, grad

    def loss_and_grad_from_counts(self, counts, label_smoothing=0.0, temperature=1.0):
        """Compute the exact same full-batch loss and gradient from a V x V count matrix."""
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError("label_smoothing must be in [0, 1)")
        v = self.vocab_size
        eps = label_smoothing
        row_totals = counts.sum(axis=1, keepdims=True)
        n = float(row_totals.sum())

        smooth_counts = (1.0 - eps) * counts + (eps / v) * row_totals
        log_p = log_softmax(self.W, temperature=temperature)
        p = np.exp(log_p)

        loss = float(-np.sum(smooth_counts * log_p) / n)
        grad = (row_totals * p - smooth_counts) / (n * temperature)
        return loss, grad

    def evaluate_nll(self, x, y, temperature=1.0):
        """Compute unsmoothed mean negative log-likelihood on (x, y) pairs."""
        log_p = log_softmax(self.W, temperature=temperature)
        return float(-np.mean(log_p[x, y]))

    def fit_gd(self, counts, lr, num_steps, label_smoothing=0.0, val_pairs=None, record_every=1):
        """Run full-batch gradient descent using the exact bigram count matrix."""
        history = []
        for step in range(num_steps):
            loss, grad = self.loss_and_grad_from_counts(counts, label_smoothing=label_smoothing)
            if step % record_every == 0:
                entry = {"step": step, "train_loss": loss}
                if val_pairs is not None:
                    entry["val_nll"] = self.evaluate_nll(val_pairs[0], val_pairs[1])
                history.append(entry)
            self.W -= lr * grad

        final_loss, _ = self.loss_and_grad_from_counts(counts, label_smoothing=label_smoothing)
        entry = {"step": num_steps, "train_loss": final_loss}
        if val_pairs is not None:
            entry["val_nll"] = self.evaluate_nll(val_pairs[0], val_pairs[1])
        history.append(entry)
        return history

    def fit_sgd(self, x, y, lr, epochs, batch_size, seed=42, label_smoothing=0.0, val_pairs=None):
        """Run mini-batch SGD over raw shuffled (x, y) bigram pairs."""
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError("label_smoothing must be in [0, 1)")
        rng = np.random.default_rng(seed)
        n = len(x)
        v = self.vocab_size
        eps = label_smoothing

        history = [{
            "epoch": 0,
            "steps": 0,
            "train_nll": self.evaluate_nll(x, y),
            "val_nll": self.evaluate_nll(val_pairs[0], val_pairs[1]) if val_pairs is not None else None,
        }]

        total_steps = 0
        for epoch in range(1, epochs + 1):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                xb = x[idx]
                yb = y[idx]
                b = len(xb)

                p = softmax(self.W[xb])
                q = np.full_like(p, eps / v)
                q[np.arange(b), yb] += 1.0 - eps
                grad_batch = (p - q) / b

                # Update only active rows instead of allocating a full V x V gradient matrix.
                np.add.at(self.W, xb, -lr * grad_batch)
                total_steps += 1

            entry = {
                "epoch": epoch,
                "steps": total_steps,
                "train_nll": self.evaluate_nll(x, y),
                "val_nll": self.evaluate_nll(val_pairs[0], val_pairs[1]) if val_pairs is not None else None,
            }
            history.append(entry)
        return history


def numerical_gradient(loss_fn, W, eps=1e-5, indices=None):
    """Estimate dL/dW using central finite differences."""
    grad = np.zeros_like(W, dtype=float)
    if indices is None:
        rows, cols = W.shape
        coords = [(i, j) for i in range(rows) for j in range(cols)]
    else:
        coords = indices

    W_work = W.astype(float, copy=True)
    for i, j in coords:
        orig = W_work[i, j]
        W_work[i, j] = orig + eps
        loss_plus = loss_fn(W_work)
        W_work[i, j] = orig - eps
        loss_minus = loss_fn(W_work)
        W_work[i, j] = orig
        grad[i, j] = (loss_plus - loss_minus) / (2.0 * eps)
    return grad


def row_hessian(logits_row, weight=1.0):
    """Compute the V x V Hessian block weight * (diag(p) - p p^T) for one context row."""
    p = softmax(logits_row)
    return weight * (np.diag(p) - np.outer(p, p))


def full_hessian(W, counts):
    """Assemble the (V^2, V^2) block-diagonal Hessian for a small Softmax bigram model."""
    v = W.shape[0]
    row_totals = counts.sum(axis=1)
    n = float(row_totals.sum())

    hessian = np.zeros((v * v, v * v), dtype=float)
    for i in range(v):
        start = i * v
        end = start + v
        hessian[start:end, start:end] = row_hessian(W[i], weight=row_totals[i] / n)
    return hessian


def mle_transition_matrix(counts):
    """Compute empirical row-normalized MLE probabilities and a boolean mask of seen contexts."""
    row_totals = counts.sum(axis=1, keepdims=True)
    seen_mask = row_totals[:, 0] > 0
    p_mle = np.zeros_like(counts, dtype=float)
    p_mle[seen_mask] = counts[seen_mask] / row_totals[seen_mask]
    return p_mle, seen_mask
