"""Section 3: Trainable V x V Softmax bigram model (grad check, Hessian, GD/SGD, MLE, Temp, LS)."""

import csv
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from probabilistic_lm.data import load_text, split_passages, split_train_val_test
from probabilistic_lm.softmax_bigram import (
    SoftmaxBigramModel,
    bigram_count_matrix,
    extract_bigram_pairs,
    full_hessian,
    mle_transition_matrix,
    numerical_gradient,
    row_hessian,
)
from probabilistic_lm.tokenization import (
    UNK_ID,
    Vocabulary,
    tokenize_chars,
    tokenize_words,
)

DATA_PATH = Path("data/raw/tiny-shakespeare.txt")
OUT_DIR = Path("results/section3")
SEED = 42

MAX_WORD_VOCAB = 1000

# GD learning rates stay safely below the global Hessian curvature bound 2 / (0.5 * max_i c_i / N):
#   char: max_i c_i / N = 0.1516  => bound = 26.38
#   word: max_i c_i / N = 0.3680  => bound = 10.87
CHAR_GD_LR = 20.0
CHAR_GD_STEPS = 1000
WORD_GD_LR = 8.0
WORD_GD_STEPS = 400

SGD_CONFIGS = {
    "character": [
        {"batch_size": 64, "lr": 1.0, "epochs": 5},
        {"batch_size": 512, "lr": 4.0, "epochs": 5},
        {"batch_size": 4096, "lr": 12.0, "epochs": 5},
    ],
    "word": [
        {"batch_size": 64, "lr": 1.0, "epochs": 3},
        {"batch_size": 512, "lr": 4.0, "epochs": 3},
        {"batch_size": 4096, "lr": 8.0, "epochs": 3},
    ],
}

TEMPERATURES = [0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
SMOOTHING_EPSILONS = [0.0, 0.01, 0.05, 0.1, 0.2]


def save_csv(path, rows):
    """Write a list of dicts to a CSV file."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_datasets():
    """Load Tiny Shakespeare splits and prepare char (full) and word (capped) bigram data."""
    text = load_text(DATA_PATH)
    splits = split_train_val_test(split_passages(text), train_ratio=0.8, val_ratio=0.1)

    datasets = {}
    for name, tok_fn, max_size in [
        ("character", tokenize_chars, None),
        ("word", tokenize_words, MAX_WORD_VOCAB),
    ]:
        train_toks = [tok_fn(p) for p in splits["train"]]
        val_toks = [tok_fn(p) for p in splits["validation"]]
        vocab = Vocabulary.from_passages(train_toks, max_size=max_size)

        train_ids = [vocab.encode(p) for p in train_toks]
        val_ids = [vocab.encode(p) for p in val_toks]
        x_tr, y_tr = extract_bigram_pairs(train_ids)
        x_va, y_va = extract_bigram_pairs(val_ids)
        counts = bigram_count_matrix(x_tr, y_tr, len(vocab))

        train_tokens_flat = [tid for p in train_ids for tid in p]
        val_tokens_flat = [tid for p in val_ids for tid in p]
        datasets[name] = {
            "vocab": vocab,
            "vocab_size": len(vocab),
            "x_train": x_tr,
            "y_train": y_tr,
            "x_val": x_va,
            "y_val": y_va,
            "counts": counts,
            "train_unk_rate": float(np.mean([t == UNK_ID for t in train_tokens_flat])),
            "val_unk_rate": float(np.mean([t == UNK_ID for t in val_tokens_flat])),
        }
    return datasets


def run_grad_check(char_data):
    """Compare analytical and central finite-difference gradients on small and real models."""
    rng = np.random.default_rng(SEED)

    # Full check on a tiny V=5 model (all 25 entries).
    v_small = 5
    x_s = rng.integers(0, v_small, size=40)
    y_s = rng.integers(0, v_small, size=40)
    w_s = rng.normal(0.0, 0.5, size=(v_small, v_small))

    model_s = SoftmaxBigramModel(v_small)
    model_s.W = w_s.copy()
    _, ana_s = model_s.loss_and_grad(x_s, y_s)

    def loss_s(w_mat):
        tmp = SoftmaxBigramModel(v_small)
        tmp.W = w_mat
        loss_val, _ = tmp.loss_and_grad(x_s, y_s)
        return loss_val

    num_s = numerical_gradient(loss_s, w_s, eps=1e-5)
    diff_s = np.abs(ana_s - num_s)

    # Spot check on 12 random coordinates of the full V=68 character model (using count matrix).
    counts = char_data["counts"]
    v_c = char_data["vocab_size"]
    w_c = rng.normal(0.0, 0.3, size=(v_c, v_c))
    coords = [(int(i), int(j)) for i, j in rng.integers(0, v_c, size=(12, 2))]

    model_c = SoftmaxBigramModel(v_c)
    model_c.W = w_c.copy()
    _, ana_c = model_c.loss_and_grad_from_counts(counts)

    def loss_c(w_mat):
        tmp = SoftmaxBigramModel(v_c)
        tmp.W = w_mat
        loss_val, _ = tmp.loss_and_grad_from_counts(counts)
        return loss_val

    num_c = numerical_gradient(loss_c, w_c, eps=1e-5, indices=coords)
    abs_errs = [abs(ana_c[i, j] - num_c[i, j]) for i, j in coords]
    rel_errs = [
        abs(ana_c[i, j] - num_c[i, j]) / max(1e-12, abs(ana_c[i, j]) + abs(num_c[i, j]))
        for i, j in coords
    ]

    return {
        "small_v5_max_abs_err": float(np.max(diff_s)),
        "small_v5_max_rel_err": float(
            np.max(diff_s / np.maximum(1e-12, np.abs(ana_s) + np.abs(num_s)))
        ),
        "char_v68_checked_coords": len(coords),
        "char_v68_max_abs_err": float(max(abs_errs)),
        "char_v68_max_rel_err": float(max(rel_errs)),
    }


def run_hessian_inspection(char_data, trained_char_model):
    """Inspect single-row Hessians across context frequencies and a full V=5 toy Hessian."""
    counts = char_data["counts"]
    vocab = char_data["vocab"]
    row_totals = counts.sum(axis=1)
    n_total = float(row_totals.sum())

    # Pick a frequent context (' '), a medium context (median seen), and a rare seen context.
    seen_ids = np.where(row_totals > 0)[0]
    sorted_seen = seen_ids[np.argsort(-row_totals[seen_ids])]
    freq_id = int(sorted_seen[0])
    med_id = int(sorted_seen[len(sorted_seen) // 2])
    rare_id = int(sorted_seen[-1])

    rows = []
    spectra = {}
    for label, cid in [("frequent", freq_id), ("medium", med_id), ("rare", rare_id)]:
        c_i = float(row_totals[cid])
        weight = c_i / n_total
        h_unif = row_hessian(np.zeros(char_data["vocab_size"]), weight=weight)
        h_trained = row_hessian(trained_char_model.W[cid], weight=weight)

        eigs_unif = np.linalg.eigvalsh(h_unif)
        eigs_trained = np.linalg.eigvalsh(h_trained)
        spectra[label] = {
            "token": repr(vocab.id_to_token[cid]),
            "eigs_trained": eigs_trained,
        }

        lam_max = float(eigs_trained[-1])
        pos_eigs = eigs_trained[eigs_trained > 1e-12]
        rows.append({
            "context_group": label,
            "token": repr(vocab.id_to_token[cid]),
            "count": int(c_i),
            "weight_ci_over_N": weight,
            "lam_min_uniform": float(eigs_unif[0]),
            "lam_max_uniform": float(eigs_unif[-1]),
            "lam_min_trained": float(eigs_trained[0]),
            "lam_max_trained": lam_max,
            "bound_half_weight": 0.5 * weight,
            "safe_lr_bound_row": 2.0 / (0.5 * weight),
            "nonzero_cond_ratio": float(lam_max / pos_eigs[0]) if len(pos_eigs) else math.inf,
        })

    # Full block-diagonal Hessian on a tiny V=5 toy model.
    rng = np.random.default_rng(SEED)
    v_toy = 5
    x_toy = rng.integers(0, v_toy, size=100)
    y_toy = rng.integers(0, v_toy, size=100)
    c_toy = bigram_count_matrix(x_toy, y_toy, v_toy)
    w_toy = rng.normal(0.0, 0.5, size=(v_toy, v_toy))
    h_toy = full_hessian(w_toy, c_toy)
    eigs_toy = np.linalg.eigvalsh(h_toy)

    toy_summary = {
        "vocab_size": v_toy,
        "matrix_shape": list(h_toy.shape),
        "lam_min": float(eigs_toy[0]),
        "lam_max": float(eigs_toy[-1]),
        "num_zero_eigvals": int(np.sum(np.abs(eigs_toy) < 1e-10)),
        "is_psd": bool(eigs_toy[0] >= -1e-12),
    }
    return rows, spectra, toy_summary


def run_gd_vs_sgd(datasets):
    """Train full-batch GD and mini-batch SGD on character and capped word datasets."""
    trained_gd = {}
    all_rows = []
    histories = {}

    gd_specs = {
        "character": (CHAR_GD_LR, CHAR_GD_STEPS, 20),
        "word": (WORD_GD_LR, WORD_GD_STEPS, 20),
    }

    for name, data in datasets.items():
        lr, steps, record_every = gd_specs[name]
        v = data["vocab_size"]
        val_pairs = (data["x_val"], data["y_val"])

        t0 = time.perf_counter()
        gd_model = SoftmaxBigramModel(v)
        gd_hist = gd_model.fit_gd(
            data["counts"],
            lr=lr,
            num_steps=steps,
            label_smoothing=0.0,
            val_pairs=val_pairs,
            record_every=record_every,
        )
        gd_time = time.perf_counter() - t0
        trained_gd[name] = gd_model
        histories[(name, "gd")] = {"lr": lr, "history": gd_hist, "seconds": gd_time}

        for h in gd_hist:
            all_rows.append({
                "tokenizer": name,
                "optimizer": "full_batch_gd",
                "batch_size": len(data["x_train"]),
                "lr": lr,
                "epoch": h["step"],  # 1 GD step = 1 full pass over the data
                "steps": h["step"],
                "train_nll": h["train_loss"],
                "val_nll": h["val_nll"],
            })

        print(
            f"[{name}] GD (lr={lr}, steps={steps}): "
            f"train={gd_hist[-1]['train_loss']:.4f}, val={gd_hist[-1]['val_nll']:.4f} ({gd_time:.2f}s)"
        )

        for cfg in SGD_CONFIGS[name]:
            bs = cfg["batch_size"]
            s_lr = cfg["lr"]
            epochs = cfg["epochs"]
            t0 = time.perf_counter()
            sgd_model = SoftmaxBigramModel(v)
            sgd_hist = sgd_model.fit_sgd(
                data["x_train"],
                data["y_train"],
                lr=s_lr,
                epochs=epochs,
                batch_size=bs,
                seed=SEED,
                label_smoothing=0.0,
                val_pairs=val_pairs,
            )
            s_time = time.perf_counter() - t0
            histories[(name, f"sgd_{bs}")] = {"lr": s_lr, "batch_size": bs, "history": sgd_hist, "seconds": s_time}

            for h in sgd_hist:
                all_rows.append({
                    "tokenizer": name,
                    "optimizer": f"sgd_b{bs}",
                    "batch_size": bs,
                    "lr": s_lr,
                    "epoch": h["epoch"],
                    "steps": h["steps"],
                    "train_nll": h["train_nll"],
                    "val_nll": h["val_nll"],
                })
            print(
                f"[{name}] SGD (B={bs}, lr={s_lr}, epochs={epochs}): "
                f"train={sgd_hist[-1]['train_nll']:.4f}, val={sgd_hist[-1]['val_nll']:.4f} ({s_time:.2f}s)"
            )

    return trained_gd, all_rows, histories


def run_mle_comparison(datasets, trained_gd):
    """Compare trained Softmax bigram vs. empirical MLE across context frequency buckets."""
    rows = []
    summaries = {}

    for name, data in datasets.items():
        counts = data["counts"]
        row_totals = counts.sum(axis=1)
        n_total = float(row_totals.sum())
        p_mle, seen = mle_transition_matrix(counts)
        p_soft = trained_gd[name].predict_probs()

        # Empirical MLE entropy (exact training NLL lower bound)
        nz = counts > 0
        mle_train_nll = float(-np.sum(counts[nz] * np.log(p_mle[nz])) / n_total)
        soft_train_nll = trained_gd[name].evaluate_nll(data["x_train"], data["y_train"])
        soft_val_nll = trained_gd[name].evaluate_nll(data["x_val"], data["y_val"])

        val_zero_rate = float(np.mean(counts[data["x_val"], data["y_val"]] == 0))
        zero_mask = seen[:, None] & (counts == 0)
        mean_prob_zero = float(np.mean(p_soft[zero_mask]))
        max_prob_zero = float(np.max(p_soft[zero_mask]))
        min_prob_zero = float(np.min(p_soft[zero_mask]))

        # Bucket seen contexts by training frequency.
        seen_ids = np.where(seen)[0]
        if name == "character":
            buckets = [
                ("rare (1-1000)", seen_ids[row_totals[seen_ids] <= 1000]),
                ("medium (1001-10000)", seen_ids[(row_totals[seen_ids] > 1000) & (row_totals[seen_ids] <= 10000)]),
                ("frequent (>10000)", seen_ids[row_totals[seen_ids] > 10000]),
            ]
        else:
            buckets = [
                ("rare (1-50)", seen_ids[row_totals[seen_ids] <= 50]),
                ("medium (51-500)", seen_ids[(row_totals[seen_ids] > 50) & (row_totals[seen_ids] <= 500)]),
                ("frequent (>500)", seen_ids[row_totals[seen_ids] > 500]),
            ]

        for b_name, cids in buckets:
            if len(cids) == 0:
                continue
            weights = row_totals[cids] / np.sum(row_totals[cids])
            tv = 0.5 * np.sum(np.abs(p_mle[cids] - p_soft[cids]), axis=1)
            kl_vals = []
            for cid in cids:
                pm = p_mle[cid]
                ps = p_soft[cid]
                mask = pm > 0
                kl_vals.append(float(np.sum(pm[mask] * np.log(pm[mask] / ps[mask]))))
            kl_arr = np.array(kl_vals)
            rows.append({
                "tokenizer": name,
                "context_bucket": b_name,
                "num_contexts": int(len(cids)),
                "weighted_tv_dist": float(np.sum(weights * tv)),
                "weighted_kl_nats": float(np.sum(weights * kl_arr)),
                "mean_tv_dist": float(np.mean(tv)),
                "mean_kl_nats": float(np.mean(kl_arr)),
            })

        summaries[name] = {
            "mle_train_nll": mle_train_nll,
            "softmax_train_nll": soft_train_nll,
            "train_nll_gap": soft_train_nll - mle_train_nll,
            "mle_val_nll": "inf",
            "mle_val_zero_rate": val_zero_rate,
            "softmax_val_nll": soft_val_nll,
            "mean_prob_on_zero_pairs": mean_prob_zero,
            "max_prob_on_zero_pairs": max_prob_zero,
            "min_prob_on_zero_pairs": min_prob_zero,
            "max_abs_logit": float(np.max(np.abs(trained_gd[name].W))),
        }

    return rows, summaries


def run_temperature_scaling(datasets, trained_gd):
    """Evaluate validation NLL and mean predictive entropy across temperatures."""
    rows = []
    best = {}
    for name, data in datasets.items():
        model = trained_gd[name]
        tok_rows = []
        for temp in TEMPERATURES:
            val_nll = model.evaluate_nll(data["x_val"], data["y_val"], temperature=temp)
            probs = model.predict_probs(temperature=temp)
            row_entropies = -np.sum(probs * np.log(np.maximum(probs, 1e-300)), axis=1)
            mean_entropy = float(np.mean(row_entropies[data["x_val"]]))
            row = {
                "tokenizer": name,
                "temperature": temp,
                "val_nll": val_nll,
                "val_ppl": math.exp(val_nll),
                "mean_pred_entropy_nats": mean_entropy,
            }
            rows.append(row)
            tok_rows.append(row)
        best[name] = min(tok_rows, key=lambda r: r["val_nll"])
    return rows, best


def run_label_smoothing(datasets):
    """Train GD models across label smoothing strengths and evaluate unsmoothed val NLL."""
    rows = []
    gd_specs = {
        "character": (CHAR_GD_LR, CHAR_GD_STEPS),
        "word": (WORD_GD_LR, WORD_GD_STEPS),
    }
    for name, data in datasets.items():
        lr, steps = gd_specs[name]
        for eps in SMOOTHING_EPSILONS:
            model = SoftmaxBigramModel(data["vocab_size"])
            model.fit_gd(data["counts"], lr=lr, num_steps=steps, label_smoothing=eps, record_every=steps)
            smooth_train_loss, _ = model.loss_and_grad_from_counts(data["counts"], label_smoothing=eps)
            unsmoothed_train_nll = model.evaluate_nll(data["x_train"], data["y_train"])
            unsmoothed_val_nll = model.evaluate_nll(data["x_val"], data["y_val"])
            probs = model.predict_probs()
            seen_mask = data["counts"].sum(axis=1) > 0
            rows.append({
                "tokenizer": name,
                "label_smoothing": eps,
                "smoothed_train_loss": smooth_train_loss,
                "unsmoothed_train_nll": unsmoothed_train_nll,
                "unsmoothed_val_nll": unsmoothed_val_nll,
                "val_ppl": math.exp(unsmoothed_val_nll),
                "max_abs_logit": float(np.max(np.abs(model.W))),
                "min_seen_row_prob": float(np.min(probs[seen_mask])),
            })
            print(
                f"[{name}] LS eps={eps:.2f}: val_nll={unsmoothed_val_nll:.4f}, "
                f"max|W|={np.max(np.abs(model.W)):.2f}, min_p={np.min(probs[seen_mask]):.2e}"
            )
    return rows


def plot_hessian_spectrum(spectra, out_dir):
    """Plot sorted eigenvalues of single-row Hessians for frequent, medium, and rare contexts."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label in ("frequent", "medium", "rare"):
        info = spectra[label]
        eigs = np.sort(info["eigs_trained"])[::-1]
        # Display positive eigenvalues on log scale (zero eigenvalue noted in title/caption).
        pos = np.maximum(eigs[:-1], 1e-16)
        ax.plot(np.arange(1, len(pos) + 1), pos, "o-", markersize=3, label=f"{label} ({info['token']})")
    ax.set_yscale("log")
    ax.set_xlabel("Eigenvalue index (excluding λ_min = 0)")
    ax.set_ylabel("Eigenvalue (log scale)")
    ax.set_title("Character Row-Hessian Spectra by Context Frequency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "hessian_spectrum.png", dpi=150)
    plt.close(fig)


def plot_gd_vs_sgd(histories, mle_summaries, out_dir):
    """Plot validation NLL across passes over the data for full-batch GD vs. mini-batch SGD."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, name in zip(axes, ("character", "word")):
        # Plot SGD curves (epochs 0..E) and GD curve over the first 40 steps (zoomed early region)
        for key, info in histories.items():
            tok_name, opt = key
            if tok_name != name:
                continue
            hist = info["history"]
            if opt == "gd":
                xs = [h["step"] for h in hist if h["step"] <= 40]
                ys = [h["val_nll"] for h in hist if h["step"] <= 40]
                ax.plot(xs, ys, "k-", linewidth=2.0, label=f"Full-batch GD (lr={info['lr']})")
            else:
                xs = [h["epoch"] for h in hist]
                ys = [h["val_nll"] for h in hist]
                ax.plot(xs, ys, "o--", label=f"SGD B={info['batch_size']} (lr={info['lr']})")

        ax.axhline(
            mle_summaries[name]["softmax_val_nll"],
            color="gray",
            linestyle=":",
            label="Long GD val NLL",
        )
        ax.set_xlabel("Full passes over training data (epochs / GD steps)")
        ax.set_ylabel("Validation NLL (nats/token)")
        title_name = "Character (V=68)" if name == "character" else f"Capped Word (V={MAX_WORD_VOCAB + 3})"
        ax.set_title(title_name)
        ax.set_xlim(0, 20)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "gd_vs_sgd.png", dpi=150)
    plt.close(fig)


def plot_mle_comparison(mle_rows, out_dir):
    """Plot weighted KL(MLE || Softmax) by context frequency bucket."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ("character", "word")):
        sub = [r for r in mle_rows if r["tokenizer"] == name]
        labels = [r["context_bucket"].replace(" (", "\n(") for r in sub]
        kls = [r["weighted_kl_nats"] for r in sub]
        ax.bar(labels, kls, color=["#c44e52", "#dd8452", "#4c72b0"])
        ax.set_ylabel("Weighted KL(MLE || Softmax) (nats)")
        ax.set_xlabel("Context frequency bucket")
        ax.set_title(f"{name.capitalize()} Gap to Empirical MLE")
    fig.tight_layout()
    fig.savefig(out_dir / "mle_comparison.png", dpi=150)
    plt.close(fig)


def plot_temperature_scaling(temp_rows, out_dir):
    """Plot validation NLL and mean predictive entropy vs. temperature T."""
    fig, (ax_nll, ax_ent) = plt.subplots(1, 2, figsize=(10, 4))
    for name in ("character", "word"):
        sub = [r for r in temp_rows if r["tokenizer"] == name]
        ts = [r["temperature"] for r in sub]
        ax_nll.plot(ts, [r["val_nll"] for r in sub], "o-", label=name.capitalize())
        ax_ent.plot(ts, [r["mean_pred_entropy_nats"] for r in sub], "o-", label=name.capitalize())
    ax_nll.axvline(1.0, color="gray", linestyle="--", linewidth=1.0)
    ax_nll.set_xlabel("Temperature T")
    ax_nll.set_ylabel("Validation NLL (nats/token)")
    ax_nll.set_title("Validation NLL vs. Temperature")
    ax_nll.legend()

    ax_ent.axvline(1.0, color="gray", linestyle="--", linewidth=1.0)
    ax_ent.set_xlabel("Temperature T")
    ax_ent.set_ylabel("Mean predictive entropy (nats)")
    ax_ent.set_title("Predictive Entropy vs. Temperature")
    ax_ent.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "temperature_scaling.png", dpi=150)
    plt.close(fig)


def plot_label_smoothing(ls_rows, out_dir):
    """Plot unsmoothed validation NLL and max |W| vs. label smoothing epsilon."""
    fig, (ax_nll, ax_w) = plt.subplots(1, 2, figsize=(10, 4))
    for name in ("character", "word"):
        sub = [r for r in ls_rows if r["tokenizer"] == name]
        eps_vals = [r["label_smoothing"] for r in sub]
        ax_nll.plot(eps_vals, [r["unsmoothed_val_nll"] for r in sub], "o-", label=name.capitalize())
        ax_w.plot(eps_vals, [r["max_abs_logit"] for r in sub], "o-", label=name.capitalize())
    ax_nll.set_xlabel("Label smoothing ε")
    ax_nll.set_ylabel("Unsmoothed Validation NLL (nats)")
    ax_nll.set_title("Validation NLL vs. Label Smoothing")
    ax_nll.legend()

    ax_w.set_xlabel("Label smoothing ε")
    ax_w.set_ylabel("Max |W[i, j]|")
    ax_w.set_title("Logit Magnitude vs. Label Smoothing")
    ax_w.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "label_smoothing.png", dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = load_datasets()

    print("Running gradient check...")
    grad_check = run_grad_check(datasets["character"])
    print(f"  V=5 max abs err: {grad_check['small_v5_max_abs_err']:.2e}")
    print(f"  Char V=68 (12 coords) max abs err: {grad_check['char_v68_max_abs_err']:.2e}")

    print("Running full-batch GD vs. mini-batch SGD...")
    trained_gd, gd_sgd_rows, histories = run_gd_vs_sgd(datasets)

    print("Inspecting Hessians...")
    hess_rows, spectra, toy_hess = run_hessian_inspection(datasets["character"], trained_gd["character"])

    print("Comparing learned Softmax bigram vs. empirical MLE...")
    mle_rows, mle_summaries = run_mle_comparison(datasets, trained_gd)

    print("Running temperature scaling sweep...")
    temp_rows, best_temps = run_temperature_scaling(datasets, trained_gd)

    print("Running label smoothing sweep...")
    ls_rows = run_label_smoothing(datasets)

    save_csv(OUT_DIR / "hessian_inspection.csv", hess_rows)
    save_csv(OUT_DIR / "gd_vs_sgd.csv", gd_sgd_rows)
    save_csv(OUT_DIR / "mle_comparison.csv", mle_rows)
    save_csv(OUT_DIR / "temperature_scaling.csv", temp_rows)
    save_csv(OUT_DIR / "label_smoothing.csv", ls_rows)

    plot_hessian_spectrum(spectra, OUT_DIR)
    plot_gd_vs_sgd(histories, mle_summaries, OUT_DIR)
    plot_mle_comparison(mle_rows, OUT_DIR)
    plot_temperature_scaling(temp_rows, OUT_DIR)
    plot_label_smoothing(ls_rows, OUT_DIR)

    summary = {
        "seed": SEED,
        "max_word_vocab": MAX_WORD_VOCAB,
        "datasets": {
            name: {
                "vocab_size": d["vocab_size"],
                "train_pairs": int(len(d["x_train"])),
                "val_pairs": int(len(d["x_val"])),
                "train_unk_rate": d["train_unk_rate"],
                "val_unk_rate": d["val_unk_rate"],
            }
            for name, d in datasets.items()
        },
        "gd_config": {
            "character": {"lr": CHAR_GD_LR, "steps": CHAR_GD_STEPS},
            "word": {"lr": WORD_GD_LR, "steps": WORD_GD_STEPS},
        },
        "sgd_config": SGD_CONFIGS,
        "gradient_check": grad_check,
        "hessian_toy_v5": toy_hess,
        "hessian_char_rows": hess_rows,
        "mle_comparison": mle_summaries,
        "best_temperatures": best_temps,
        "label_smoothing": ls_rows,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved all Section 3 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
