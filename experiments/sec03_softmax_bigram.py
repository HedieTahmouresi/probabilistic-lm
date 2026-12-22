"""Section 3: Trainable V x V Softmax bigram model (grad check, Hessian, GD/SGD, MLE, Temp, LS)."""

import math
from pathlib import Path
import time
import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.softmax_bigram import (
    SoftmaxBigramModel,
    bigram_count_matrix,
    extract_bigram_pairs,
    full_hessian,
    mle_transition_matrix,
    numerical_gradient,
    row_hessian,
)
from probabilistic_lm.tokenization import UNK_ID

OUT_DIR = Path("results/section3")
SEED = 42
MAX_WORD_VOCAB = 1000

# GD step sizes sit safely below 2 / (0.5 * max_i c_i / N): 26.38 (char), 10.87 (word).
GD_CONFIGS = {"character": (20.0, 1000), "word": (8.0, 400)}
SGD_CONFIGS = {
    "character": [(64, 1.0, 5), (512, 4.0, 5), (4096, 12.0, 5)],
    "word": [(64, 1.0, 3), (512, 4.0, 3), (4096, 8.0, 3)],
}
TEMPERATURES = [0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
SMOOTHING_EPSILONS = [0.0, 0.01, 0.05, 0.1, 0.2]


def prepare_datasets():
    """Load char (full) and word (capped) bigram arrays and count matrices."""
    raw = load_shakespeare(max_word_vocab=MAX_WORD_VOCAB)
    datasets = {}
    for name in ("character", "word"):
        d = raw[name]
        x_tr, y_tr = extract_bigram_pairs(d["train"])
        x_va, y_va = extract_bigram_pairs(d["val"])
        vocab_size = len(d["vocab"])
        datasets[name] = {
            "vocab": d["vocab"],
            "vocab_size": vocab_size,
            "x_train": x_tr,
            "y_train": y_tr,
            "x_val": x_va,
            "y_val": y_va,
            "counts": bigram_count_matrix(x_tr, y_tr, vocab_size),
            "train_unk_rate": float(np.mean([t == UNK_ID for p in d["train"] for t in p])),
            "val_unk_rate": float(np.mean([t == UNK_ID for p in d["val"] for t in p])),
            "train_target_unk_rate": float(np.mean(y_tr == UNK_ID)),
            "val_target_unk_rate": float(np.mean(y_va == UNK_ID)),
        }
    return datasets


def _check_gradient(vocab_size, w_init, loss_and_grad_fn, indices=None):
    """Return (max_abs_err, max_rel_err) between analytical and numerical gradients."""
    model = SoftmaxBigramModel(vocab_size)
    model.W = w_init.copy()
    _, ana = loss_and_grad_fn(model)

    def loss_only(w_mat):
        tmp = SoftmaxBigramModel(vocab_size)
        tmp.W = w_mat
        loss_val, _ = loss_and_grad_fn(tmp)
        return loss_val

    num = numerical_gradient(loss_only, w_init, indices=indices)
    if indices is None:
        diff = np.abs(ana - num)
        rel = diff / np.maximum(1e-12, np.abs(ana) + np.abs(num))
        return float(np.max(diff)), float(np.max(rel))

    abs_errs = [abs(ana[i, j] - num[i, j]) for i, j in indices]
    rel_errs = [
        err / max(1e-12, abs(ana[i, j]) + abs(num[i, j]))
        for err, (i, j) in zip(abs_errs, indices)
    ]
    return float(max(abs_errs)), float(max(rel_errs))


def run_grad_check(char_data):
    """Compare analytical and central finite-difference gradients on V=5 and char V=68."""
    rng = np.random.default_rng(SEED)

    # 1. Small V=5 toy check (all 25 entries, pair-level loss).
    v_small = 5
    x_small = rng.integers(0, v_small, size=40)
    y_small = rng.integers(0, v_small, size=40)
    w_small = rng.normal(0.0, 0.5, size=(v_small, v_small))
    small_abs, small_rel = _check_gradient(
        v_small, w_small, lambda m: m.loss_and_grad(x_small, y_small)
    )

    # 2. Full character V=68 check (12 random entries, count-matrix loss).
    v_char = char_data["vocab_size"]
    counts = char_data["counts"]
    w_char = rng.normal(0.0, 0.3, size=(v_char, v_char))
    coords = [(int(i), int(j)) for i, j in rng.integers(0, v_char, size=(12, 2))]
    char_abs, char_rel = _check_gradient(
        v_char, w_char, lambda m: m.loss_and_grad_from_counts(counts), indices=coords
    )

    return {
        "small_v5_max_abs_err": small_abs,
        "small_v5_max_rel_err": small_rel,
        "char_v68_checked_coords": len(coords),
        "char_v68_max_abs_err": char_abs,
        "char_v68_max_rel_err": char_rel,
    }


def run_gd_vs_sgd(datasets):
    """Train full-batch GD and mini-batch SGD on character and capped word datasets."""
    trained_gd = {}
    rows = []
    histories = {}
    run_summaries = []

    for name, d in datasets.items():
        lr, steps = GD_CONFIGS[name]
        val_pairs = (d["x_val"], d["y_val"])

        t0 = time.perf_counter()
        gd = SoftmaxBigramModel(d["vocab_size"])
        gd_hist = gd.fit_gd(d["counts"], lr=lr, num_steps=steps, val_pairs=val_pairs, record_every=1)
        elapsed = time.perf_counter() - t0
        trained_gd[name] = gd
        histories[(name, "gd")] = {"lr": lr, "history": gd_hist}

        for h in gd_hist:
            rows.append({
                "tokenizer": name,
                "optimizer": "full_batch_gd",
                "batch_size": len(d["x_train"]),
                "lr": lr,
                "epoch": h["epoch"],
                "steps": h["steps"],
                "train_nll": h["train_nll"],
                "val_nll": h["val_nll"],
            })
        run_summaries.append({
            "tokenizer": name,
            "optimizer": "full_batch_gd",
            "batch_size": len(d["x_train"]),
            "lr": lr,
            "passes": steps,
            "updates": steps,
            "final_train_nll": gd_hist[-1]["train_nll"],
            "final_val_nll": gd_hist[-1]["val_nll"],
            "elapsed_sec": elapsed,
        })
        print(
            f"[{name}] GD (lr={lr}, steps={steps}): "
            f"train={gd_hist[-1]['train_nll']:.4f}, val={gd_hist[-1]['val_nll']:.4f} ({elapsed:.2f}s)"
        )

        for batch_size, sgd_lr, epochs in SGD_CONFIGS[name]:
            t0 = time.perf_counter()
            sgd = SoftmaxBigramModel(d["vocab_size"])
            sgd_hist = sgd.fit_sgd(
                d["x_train"], d["y_train"],
                lr=sgd_lr, epochs=epochs, batch_size=batch_size, seed=SEED, val_pairs=val_pairs,
            )
            elapsed = time.perf_counter() - t0
            histories[(name, f"sgd_{batch_size}")] = {
                "lr": sgd_lr,
                "batch_size": batch_size,
                "history": sgd_hist,
            }
            for h in sgd_hist:
                rows.append({
                    "tokenizer": name,
                    "optimizer": f"sgd_b{batch_size}",
                    "batch_size": batch_size,
                    "lr": sgd_lr,
                    "epoch": h["epoch"],
                    "steps": h["steps"],
                    "train_nll": h["train_nll"],
                    "val_nll": h["val_nll"],
                })
            run_summaries.append({
                "tokenizer": name,
                "optimizer": f"sgd_b{batch_size}",
                "batch_size": batch_size,
                "lr": sgd_lr,
                "passes": epochs,
                "updates": sgd_hist[-1]["steps"],
                "final_train_nll": sgd_hist[-1]["train_nll"],
                "final_val_nll": sgd_hist[-1]["val_nll"],
                "elapsed_sec": elapsed,
            })
            print(
                f"[{name}] SGD (B={batch_size}, lr={sgd_lr}, epochs={epochs}): "
                f"train={sgd_hist[-1]['train_nll']:.4f}, val={sgd_hist[-1]['val_nll']:.4f} ({elapsed:.2f}s)"
            )

    return trained_gd, rows, histories, run_summaries


def run_hessian_inspection(datasets, trained_char):
    """Inspect single-row Hessians across frequencies, global bounds, and a V=5 toy Hessian."""
    global_curvature = {}
    for name, d in datasets.items():
        totals = d["counts"].sum(axis=1)
        top_id = int(np.argmax(totals))
        max_weight = float(totals[top_id] / totals.sum())
        global_curvature[name] = {
            "max_token": repr(d["vocab"].id_to_token[top_id]),
            "max_count": int(totals[top_id]),
            "max_row_weight": max_weight,
            "safe_lr_bound": 2.0 / (0.5 * max_weight),
        }

    char_data = datasets["character"]
    row_totals = char_data["counts"].sum(axis=1)
    n_total = float(row_totals.sum())

    seen_ids = np.where(row_totals > 0)[0]
    seen_sorted = seen_ids[np.argsort(-row_totals[seen_ids])]
    picks = [
        ("frequent", int(seen_sorted[0])),
        ("medium", int(seen_sorted[len(seen_sorted) // 2])),
        ("rare", int(seen_sorted[-1])),
    ]

    rows = []
    spectra = {}
    for label, cid in picks:
        weight = float(row_totals[cid]) / n_total
        eigs_unif = np.linalg.eigvalsh(row_hessian(np.zeros(char_data["vocab_size"]), weight=weight))
        eigs_trained = np.linalg.eigvalsh(row_hessian(trained_char.W[cid], weight=weight))
        tok_str = repr(char_data["vocab"].id_to_token[cid])
        spectra[label] = {"token": tok_str, "eigs_trained": eigs_trained}

        pos = eigs_trained[eigs_trained > 1e-12 * eigs_trained[-1]]
        cond_ratio = float(eigs_trained[-1] / pos[0]) if len(pos) > 0 else math.inf
        rows.append({
            "context_group": label,
            "token": tok_str,
            "count": int(row_totals[cid]),
            "weight_ci_over_N": weight,
            "lam_min_uniform": float(eigs_unif[0]),
            "lam_max_uniform": float(eigs_unif[-1]),
            "lam_min_trained": float(eigs_trained[0]),
            "lam_max_trained": float(eigs_trained[-1]),
            "bound_half_weight": 0.5 * weight,
            "safe_lr_bound_row": 2.0 / (0.5 * weight),
            "nonzero_cond_ratio": cond_ratio,
        })

    rng = np.random.default_rng(SEED)
    v_toy = 5
    c_toy = bigram_count_matrix(rng.integers(0, v_toy, 100), rng.integers(0, v_toy, 100), v_toy)
    w_toy = rng.normal(0.0, 0.5, (v_toy, v_toy))
    eigs_toy = np.linalg.eigvalsh(full_hessian(w_toy, c_toy))
    toy_summary = {
        "vocab_size": v_toy,
        "matrix_shape": [v_toy * v_toy, v_toy * v_toy],
        "lam_min": float(eigs_toy[0]),
        "lam_max": float(eigs_toy[-1]),
        "num_zero_eigvals": int(np.sum(np.abs(eigs_toy) < 1e-10)),
        "is_psd": bool(eigs_toy[0] >= -1e-12),
    }
    return rows, spectra, toy_summary, global_curvature


def run_mle_comparison(datasets, trained_gd):
    """Compare trained Softmax bigram vs. empirical MLE across context frequency buckets."""
    bucket_cuts = {"character": (1000, 10000), "word": (50, 500)}
    rows = []
    summaries = {}

    for name, d in datasets.items():
        counts = d["counts"]
        row_totals = counts.sum(axis=1)
        p_mle, seen = mle_transition_matrix(counts)
        p_soft = trained_gd[name].predict_probs()

        nonzero = counts > 0
        mle_train_nll = float(-np.sum(counts[nonzero] * np.log(p_mle[nonzero])) / row_totals.sum())
        soft_train_nll = trained_gd[name].evaluate_nll(d["x_train"], d["y_train"])
        soft_val_nll = trained_gd[name].evaluate_nll(d["x_val"], d["y_val"])

        lo, hi = bucket_cuts[name]
        seen_ids = np.where(seen)[0]
        buckets = [
            (f"rare (1-{lo})", seen_ids[row_totals[seen_ids] <= lo]),
            (f"medium ({lo + 1}-{hi})", seen_ids[(row_totals[seen_ids] > lo) & (row_totals[seen_ids] <= hi)]),
            (f"frequent (>{hi})", seen_ids[row_totals[seen_ids] > hi]),
        ]

        freq_train_share = 0.0
        freq_val_share = 0.0
        for bucket_name, cids in buckets:
            if len(cids) == 0:
                continue
            weights = row_totals[cids] / row_totals[cids].sum()
            pm = p_mle[cids]
            ps = p_soft[cids]
            tv = 0.5 * np.sum(np.abs(pm - ps), axis=1)

            pos = pm > 0
            kl_terms = np.zeros_like(pm)
            kl_terms[pos] = pm[pos] * np.log(pm[pos] / ps[pos])
            kl = np.sum(kl_terms, axis=1)

            train_share = float(row_totals[cids].sum() / row_totals.sum())
            val_share = float(np.mean(np.isin(d["x_val"], cids)))
            if bucket_name.startswith("frequent"):
                freq_train_share = train_share
                freq_val_share = val_share

            rows.append({
                "tokenizer": name,
                "context_bucket": bucket_name,
                "num_contexts": int(len(cids)),
                "train_pair_share": train_share,
                "val_pair_share": val_share,
                "weighted_tv_dist": float(np.sum(weights * tv)),
                "weighted_kl_nats": float(np.sum(weights * kl)),
                "mean_tv_dist": float(np.mean(tv)),
                "mean_kl_nats": float(np.mean(kl)),
            })

        zero_mask = seen[:, None] & (counts == 0)
        summaries[name] = {
            "mle_train_nll": mle_train_nll,
            "softmax_train_nll": soft_train_nll,
            "train_nll_gap": soft_train_nll - mle_train_nll,
            "mle_val_nll": "inf",
            "mle_val_zero_rate": float(np.mean(counts[d["x_val"], d["y_val"]] == 0)),
            "softmax_val_nll": soft_val_nll,
            "frequent_train_pair_share": freq_train_share,
            "frequent_val_pair_share": freq_val_share,
            "mean_prob_on_zero_pairs": float(np.mean(p_soft[zero_mask])),
            "max_prob_on_zero_pairs": float(np.max(p_soft[zero_mask])),
            "min_prob_on_zero_pairs": float(np.min(p_soft[zero_mask])),
            "max_abs_logit": float(np.max(np.abs(trained_gd[name].W))),
        }

    return rows, summaries


def run_temp_and_smoothing(datasets, trained_gd):
    """Run temperature scaling sweep and label smoothing sweep."""
    temp_rows = []
    best_temps = {}
    ls_rows = []

    for name, d in datasets.items():
        tok_temp_rows = []
        for temp in TEMPERATURES:
            val_nll = trained_gd[name].evaluate_nll(d["x_val"], d["y_val"], temperature=temp)
            probs = trained_gd[name].predict_probs(temperature=temp)
            row_entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-300)), axis=1)
            row = {
                "tokenizer": name,
                "temperature": temp,
                "val_nll": val_nll,
                "val_ppl": math.exp(val_nll),
                "mean_pred_entropy_nats": float(np.mean(row_entropy[d["x_val"]])),
            }
            temp_rows.append(row)
            tok_temp_rows.append(row)
        best_temps[name] = min(tok_temp_rows, key=lambda r: r["val_nll"])

        lr, steps = GD_CONFIGS[name]
        seen_mask = d["counts"].sum(axis=1) > 0
        for eps in SMOOTHING_EPSILONS:
            model = SoftmaxBigramModel(d["vocab_size"])
            model.fit_gd(d["counts"], lr=lr, num_steps=steps, label_smoothing=eps, record_every=steps)
            smoothed_loss, _ = model.loss_and_grad_from_counts(d["counts"], label_smoothing=eps)
            val_nll = model.evaluate_nll(d["x_val"], d["y_val"])
            ls_rows.append({
                "tokenizer": name,
                "label_smoothing": eps,
                "smoothed_train_loss": smoothed_loss,
                "unsmoothed_train_nll": model.evaluate_nll(d["x_train"], d["y_train"]),
                "unsmoothed_val_nll": val_nll,
                "val_ppl": math.exp(val_nll),
                "max_abs_logit": float(np.max(np.abs(model.W))),
                "min_seen_row_prob": float(np.min(model.predict_probs()[seen_mask])),
            })

    return temp_rows, best_temps, ls_rows


def plot_hessian_spectrum(spectra):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label in ("frequent", "medium", "rare"):
        sorted_eigs = np.sort(spectra[label]["eigs_trained"])[::-1][:-1]
        eigs = np.maximum(sorted_eigs, 1e-16)
        ax.plot(np.arange(1, len(eigs) + 1), eigs, "o-", markersize=3, label=f"{label} ({spectra[label]['token']})")
    ax.set_yscale("log")
    ax.set_xlabel(r"Eigenvalue index (excluding $\lambda_{\min} = 0$)")
    ax.set_ylabel("Eigenvalue (log scale)")
    ax.set_title("Character Row-Hessian Spectra")
    ax.legend()
    save_fig(fig, OUT_DIR / "hessian_spectrum.png")


def plot_gd_vs_sgd(histories, mle_summaries):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, name in zip(axes, ("character", "word")):
        for (tok, opt), info in histories.items():
            if tok != name:
                continue
            hist = info["history"]
            if opt == "gd":
                pts = [h for h in hist if h["epoch"] <= 20]
                ax.plot([h["epoch"] for h in pts], [h["val_nll"] for h in pts], "k-", lw=2, label=f"GD (lr={info['lr']})")
            else:
                ax.plot([h["epoch"] for h in hist], [h["val_nll"] for h in hist], "o--", label=f"SGD B={info['batch_size']} (lr={info['lr']})")
        gd_steps = GD_CONFIGS[name][1]
        ax.axhline(mle_summaries[name]["softmax_val_nll"], color="gray", ls=":", label=f"GD step {gd_steps} val NLL")
        ax.set_xlabel("Passes over training data")
        ax.set_ylabel("Validation NLL (nats)")
        ax.set_xlim(0, 20)
        ax.set_title(f"{name.capitalize()} GD vs. SGD")
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "gd_vs_sgd.png")


def plot_mle_gap(mle_rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ("character", "word")):
        sub = [r for r in mle_rows if r["tokenizer"] == name]
        labels = [r["context_bucket"].replace(" (", "\n(") for r in sub]
        ax.bar(labels, [r["weighted_kl_nats"] for r in sub])
        ax.set_xlabel("Context frequency bucket")
        ax.set_ylabel("Weighted KL(MLE || Softmax) (nats)")
        ax.set_title(f"{name.capitalize()} Gap to MLE")
    save_fig(fig, OUT_DIR / "mle_comparison.png")


def plot_temperature(temp_rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for name in ("character", "word"):
        sub = [r for r in temp_rows if r["tokenizer"] == name]
        temps = [r["temperature"] for r in sub]
        ax1.plot(temps, [r["val_nll"] for r in sub], "o-", label=name.capitalize())
        ax2.plot(temps, [r["mean_pred_entropy_nats"] for r in sub], "o-", label=name.capitalize())
    for ax in (ax1, ax2):
        ax.axvline(1.0, color="gray", ls="--", lw=1)
        ax.legend()
    ax1.set_xlabel("Temperature T")
    ax1.set_ylabel("Validation NLL (nats)")
    ax1.set_title("Validation NLL vs. Temperature")
    ax2.set_xlabel("Temperature T")
    ax2.set_ylabel("Mean predictive entropy (nats)")
    ax2.set_title("Entropy vs. Temperature")
    save_fig(fig, OUT_DIR / "temperature_scaling.png")


def plot_label_smoothing(ls_rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for name in ("character", "word"):
        sub = [r for r in ls_rows if r["tokenizer"] == name]
        eps_vals = [r["label_smoothing"] for r in sub]
        ax1.plot(eps_vals, [r["unsmoothed_val_nll"] for r in sub], "o-", label=name.capitalize())
        ax2.plot(eps_vals, [r["max_abs_logit"] for r in sub], "o-", label=name.capitalize())
    ax1.set_xlabel(r"Label smoothing $\varepsilon$")
    ax1.set_ylabel("Unsmoothed Val NLL (nats)")
    ax1.set_title("Val NLL vs. Label Smoothing")
    ax1.legend()
    ax2.set_xlabel(r"Label smoothing $\varepsilon$")
    ax2.set_ylabel("Max |W[i, j]|")
    ax2.set_title("Logit Magnitude vs. Label Smoothing")
    ax2.legend()
    save_fig(fig, OUT_DIR / "label_smoothing.png")


def main():
    datasets = prepare_datasets()
    grad_check = run_grad_check(datasets["character"])
    trained_gd, gd_sgd_rows, histories, run_summaries = run_gd_vs_sgd(datasets)
    hess_rows, spectra, toy_hess, global_curvature = run_hessian_inspection(datasets, trained_gd["character"])
    mle_rows, mle_summaries = run_mle_comparison(datasets, trained_gd)
    temp_rows, best_temps, ls_rows = run_temp_and_smoothing(datasets, trained_gd)

    save_csv(OUT_DIR / "hessian_inspection.csv", hess_rows)
    save_csv(OUT_DIR / "gd_vs_sgd.csv", gd_sgd_rows)
    save_csv(OUT_DIR / "mle_comparison.csv", mle_rows)
    save_csv(OUT_DIR / "temperature_scaling.csv", temp_rows)
    save_csv(OUT_DIR / "label_smoothing.csv", ls_rows)

    plot_hessian_spectrum(spectra)
    plot_gd_vs_sgd(histories, mle_summaries)
    plot_mle_gap(mle_rows)
    plot_temperature(temp_rows)
    plot_label_smoothing(ls_rows)

    dataset_summary = {}
    for name, d in datasets.items():
        dataset_summary[name] = {
            "vocab_size": d["vocab_size"],
            "train_pairs": len(d["x_train"]),
            "val_pairs": len(d["x_val"]),
            "train_unk_rate": d["train_unk_rate"],
            "val_unk_rate": d["val_unk_rate"],
            "train_target_unk_rate": d["train_target_unk_rate"],
            "val_target_unk_rate": d["val_target_unk_rate"],
        }

    save_json(OUT_DIR / "summary.json", {
        "seed": SEED,
        "max_word_vocab": MAX_WORD_VOCAB,
        "datasets": dataset_summary,
        "gradient_check": grad_check,
        "hessian_global_bounds": global_curvature,
        "hessian_toy_v5": toy_hess,
        "hessian_char_rows": hess_rows,
        "optimization_runs": run_summaries,
        "mle_comparison": mle_summaries,
        "best_temperatures": best_temps,
        "label_smoothing": ls_rows,
    })
    print(
        f"Grad check max abs err: V=5 {grad_check['small_v5_max_abs_err']:.2e}, "
        f"Char V=68 {grad_check['char_v68_max_abs_err']:.2e}"
    )
    print(f"Saved all Section 3 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
