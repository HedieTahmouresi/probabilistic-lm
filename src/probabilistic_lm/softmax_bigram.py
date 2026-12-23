"""Trainable V x V Softmax bigram language model."""

import numpy as np

from probabilistic_lm.tokenization import add_boundaries


def extract_bigram_pairs(encoded_passages):
    """Build (context_id, target_id) arrays from encoded passages with BOS/EOS boundaries."""
    xs, ys = [], []
    for passage in encoded_passages:
        seq = add_boundaries(passage, order=2)
        if len(seq) >= 2:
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


def _smoothed_targets(y, vocab_size, eps):
    if not (0.0 <= eps < 1.0):
        raise ValueError("label_smoothing must be in [0, 1)")
    q = np.full((len(y), vocab_size), eps / vocab_size, dtype=float)
    q[np.arange(len(y)), y] += 1.0 - eps
    return q


class SoftmaxBigramModel:
    """Bigram model parameterized by a V x V logit matrix W."""

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        # Keep all V columns (including <BOS>) to match the V x V logit spec, keep all V^2
        # logits finite under label smoothing, and form the full V^2 x V^2 Hessian (unlike NGramModel).
        self.W = np.zeros((vocab_size, vocab_size), dtype=float)

    def predict_probs(self, context_id=None, temperature=1.0):
        """Return next-token probabilities for one context row or all V rows."""
        logits = self.W[context_id] if context_id is not None else self.W
        return softmax(logits, temperature=temperature)

    def loss_and_grad(self, x, y, label_smoothing=0.0, temperature=1.0):
        """Compute cross-entropy loss and analytical gradient from raw (x, y) pairs."""
        x = np.asarray(x, dtype=np.int64)
        y = np.asarray(y, dtype=np.int64)
        n = len(x)

        log_p = log_softmax(self.W[x], temperature=temperature)
        p = np.exp(log_p)
        q = _smoothed_targets(y, self.vocab_size, label_smoothing)

        loss = float(-np.sum(q * log_p) / n)
        grad = np.zeros_like(self.W)
        np.add.at(grad, x, (p - q) / (n * temperature))
        return loss, grad

    def loss_and_grad_from_counts(self, counts, label_smoothing=0.0, temperature=1.0):
        """Compute the exact same full-batch loss and gradient from a V x V count matrix."""
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError("label_smoothing must be in [0, 1)")
        row_totals = counts.sum(axis=1, keepdims=True)
        n = float(row_totals.sum())

        smooth_counts = (1.0 - label_smoothing) * counts + (label_smoothing / self.vocab_size) * row_totals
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
        n = float(counts.sum())
        for step in range(num_steps + 1):
            loss, grad = self.loss_and_grad_from_counts(counts, label_smoothing=label_smoothing)
            if step % record_every == 0 or step == num_steps:
                if label_smoothing == 0.0:
                    train_nll = loss
                else:
                    train_nll = float(-np.sum(counts * log_softmax(self.W)) / n)
                entry = {
                    "epoch": step,
                    "steps": step,
                    "train_loss": loss,
                    "train_nll": train_nll,
                }
                if val_pairs is not None:
                    entry["val_nll"] = self.evaluate_nll(val_pairs[0], val_pairs[1])
                history.append(entry)
            if step < num_steps:
                self.W -= lr * grad
        return history

    def fit_sgd(self, x, y, lr, epochs, batch_size, seed=42, label_smoothing=0.0, val_pairs=None):
        """Run mini-batch SGD over raw shuffled (x, y) bigram pairs."""
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError("label_smoothing must be in [0, 1)")
        rng = np.random.default_rng(seed)
        n = len(x)
        history = []
        total_steps = 0

        for epoch in range(epochs + 1):
            log_p = log_softmax(self.W)
            train_nll = float(-np.mean(log_p[x, y]))
            if label_smoothing == 0.0:
                train_loss = train_nll
            else:
                # Averaging log_p across each row gives the exact uniform CE term without an (N, V) matrix.
                uniform_ce = float(-np.mean(log_p.mean(axis=1)[x]))
                train_loss = (1.0 - label_smoothing) * train_nll + label_smoothing * uniform_ce

            entry = {
                "epoch": epoch,
                "steps": total_steps,
                "train_loss": train_loss,
                "train_nll": train_nll,
            }
            if val_pairs is not None:
                entry["val_nll"] = self.evaluate_nll(val_pairs[0], val_pairs[1])
            history.append(entry)

            if epoch < epochs:
                order = rng.permutation(n)
                for start in range(0, n, batch_size):
                    idx = order[start : start + batch_size]
                    xb, yb = x[idx], y[idx]
                    p = softmax(self.W[xb])
                    q = _smoothed_targets(yb, self.vocab_size, label_smoothing)
                    # Update only active rows instead of allocating a full V x V gradient matrix.
                    np.add.at(self.W, xb, -lr * (p - q) / len(xb))
                    total_steps += 1
        return history


def numerical_gradient(loss_fn, W, eps=1e-5, indices=None):
    """Estimate dL/dW using central finite differences."""
    grad = np.zeros_like(W, dtype=float)
    coords = indices if indices is not None else [(i, j) for i in range(W.shape[0]) for j in range(W.shape[1])]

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
        s = slice(i * v, (i + 1) * v)
        hessian[s, s] = row_hessian(W[i], weight=row_totals[i] / n)
    return hessian


def mle_transition_matrix(counts):
    """Compute empirical row-normalized MLE probabilities and a boolean mask of seen contexts."""
    row_totals = counts.sum(axis=1, keepdims=True)
    seen_mask = row_totals[:, 0] > 0
    p_mle = np.zeros_like(counts, dtype=float)
    p_mle[seen_mask] = counts[seen_mask] / row_totals[seen_mask]
    return p_mle, seen_mask
