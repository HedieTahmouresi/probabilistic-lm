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
        v = len(d["vocab"])
        datasets[name] = {
            "vocab": d["vocab"],
            "vocab_size": v,
            "x_train": x_tr, "y_train": y_tr,
            "x_val": x_va, "y_val": y_va,
            "counts": bigram_count_matrix(x_tr, y_tr, v),
            "train_unk_rate": float(np.mean([t == UNK_ID for p in d["train"] for t in p])),
            "val_unk_rate": float(np.mean([t == UNK_ID for p in d["val"] for t in p])),
        }
    return datasets


def _loss_only(v, w_mat, call_fn):
    m = SoftmaxBigramModel(v)
    m.W = w_mat
    return call_fn(m)[0]


def run_grad_check(char_data):
    """Compare analytical and central finite-difference gradients on small V=5 and char V=68."""
    rng = np.random.default_rng(SEED)

    v_s = 5
    x_s, y_s = rng.integers(0, v_s, size=40), rng.integers(0, v_s, size=40)
    w_s = rng.normal(0.0, 0.5, size=(v_s, v_s))
    m_s = SoftmaxBigramModel(v_s)
    m_s.W = w_s.copy()
    _, ana_s = m_s.loss_and_grad(x_s, y_s)
    num_s = numerical_gradient(lambda w: _loss_only(v_s, w, lambda m: m.loss_and_grad(x_s, y_s)), w_s)
    diff_s = np.abs(ana_s - num_s)

    v_c, counts = char_data["vocab_size"], char_data["counts"]
    w_c = rng.normal(0.0, 0.3, size=(v_c, v_c))
    coords = [(int(i), int(j)) for i, j in rng.integers(0, v_c, size=(12, 2))]
    m_c = SoftmaxBigramModel(v_c)
    m_c.W = w_c.copy()
    _, ana_c = m_c.loss_and_grad_from_counts(counts)
    num_c = numerical_gradient(lambda w: _loss_only(v_c, w, lambda m: m.loss_and_grad_from_counts(counts)), w_c, indices=coords)
    abs_c = [abs(ana_c[i, j] - num_c[i, j]) for i, j in coords]
    rel_c = [abs(ana_c[i, j] - num_c[i, j]) / max(1e-12, abs(ana_c[i, j]) + abs(num_c[i, j])) for i, j in coords]

    return {
        "small_v5_max_abs_err": float(np.max(diff_s)),
        "small_v5_max_rel_err": float(np.max(diff_s / np.maximum(1e-12, np.abs(ana_s) + np.abs(num_s)))),
        "char_v68_checked_coords": len(coords),
        "char_v68_max_abs_err": float(max(abs_c)),
        "char_v68_max_rel_err": float(max(rel_c)),
    }


def run_gd_vs_sgd(datasets):
    """Train full-batch GD and mini-batch SGD on character and capped word datasets."""
    trained_gd, rows, histories = {}, [], {}
    for name, d in datasets.items():
        lr, steps = GD_CONFIGS[name]
        val_pairs = (d["x_val"], d["y_val"])

        t0 = time.perf_counter()
        gd = SoftmaxBigramModel(d["vocab_size"])
        gd_hist = gd.fit_gd(d["counts"], lr=lr, num_steps=steps, val_pairs=val_pairs, record_every=20)
        trained_gd[name] = gd
        histories[(name, "gd")] = {"lr": lr, "history": gd_hist}
        for h in gd_hist:
            rows.append({"tokenizer": name, "optimizer": "full_batch_gd", "batch_size": len(d["x_train"]), "lr": lr, "epoch": h["step"], "steps": h["step"], "train_nll": h["train_loss"], "val_nll": h["val_nll"]})
        print(f"[{name}] GD (lr={lr}, steps={steps}): train={gd_hist[-1]['train_loss']:.4f}, val={gd_hist[-1]['val_nll']:.4f} ({time.perf_counter()-t0:.2f}s)")

        for bs, s_lr, epochs in SGD_CONFIGS[name]:
            t0 = time.perf_counter()
            sgd = SoftmaxBigramModel(d["vocab_size"])
            sgd_hist = sgd.fit_sgd(d["x_train"], d["y_train"], lr=s_lr, epochs=epochs, batch_size=bs, seed=SEED, val_pairs=val_pairs)
            histories[(name, f"sgd_{bs}")] = {"lr": s_lr, "batch_size": bs, "history": sgd_hist}
            for h in sgd_hist:
                rows.append({"tokenizer": name, "optimizer": f"sgd_b{bs}", "batch_size": bs, "lr": s_lr, "epoch": h["epoch"], "steps": h["steps"], "train_nll": h["train_nll"], "val_nll": h["val_nll"]})
            print(f"[{name}] SGD (B={bs}, lr={s_lr}, epochs={epochs}): train={sgd_hist[-1]['train_nll']:.4f}, val={sgd_hist[-1]['val_nll']:.4f} ({time.perf_counter()-t0:.2f}s)")
    return trained_gd, rows, histories


def run_hessian_inspection(char_data, trained_char):
    """Inspect single-row Hessians across frequencies and a full V=5 toy Hessian."""
    row_totals = char_data["counts"].sum(axis=1)
    n_total = float(row_totals.sum())
    seen_sorted = np.where(row_totals > 0)[0]
    seen_sorted = seen_sorted[np.argsort(-row_totals[seen_sorted])]
    picks = [("frequent", int(seen_sorted[0])), ("medium", int(seen_sorted[len(seen_sorted) // 2])), ("rare", int(seen_sorted[-1]))]

    rows, spectra = [], {}
    for label, cid in picks:
        w = float(row_totals[cid]) / n_total
        e_unif = np.linalg.eigvalsh(row_hessian(np.zeros(char_data["vocab_size"]), weight=w))
        e_tr = np.linalg.eigvalsh(row_hessian(trained_char.W[cid], weight=w))
        tok = repr(char_data["vocab"].id_to_token[cid])
        spectra[label] = {"token": tok, "eigs_trained": e_tr}
        pos = e_tr[e_tr > 1e-12]
        rows.append({
            "context_group": label, "token": tok, "count": int(row_totals[cid]), "weight_ci_over_N": w,
            "lam_min_uniform": float(e_unif[0]), "lam_max_uniform": float(e_unif[-1]),
            "lam_min_trained": float(e_tr[0]), "lam_max_trained": float(e_tr[-1]),
            "bound_half_weight": 0.5 * w, "safe_lr_bound_row": 2.0 / (0.5 * w),
            "nonzero_cond_ratio": float(e_tr[-1] / pos[0]) if len(pos) else math.inf,
        })

    rng = np.random.default_rng(SEED)
    v_toy = 5
    c_toy = bigram_count_matrix(rng.integers(0, v_toy, 100), rng.integers(0, v_toy, 100), v_toy)
    e_toy = np.linalg.eigvalsh(full_hessian(rng.normal(0.0, 0.5, (v_toy, v_toy)), c_toy))
    toy_summary = {
        "vocab_size": v_toy, "matrix_shape": [v_toy * v_toy, v_toy * v_toy],
        "lam_min": float(e_toy[0]), "lam_max": float(e_toy[-1]),
        "num_zero_eigvals": int(np.sum(np.abs(e_toy) < 1e-10)), "is_psd": bool(e_toy[0] >= -1e-12),
    }
    return rows, spectra, toy_summary


def run_mle_comparison(datasets, trained_gd):
    """Compare trained Softmax bigram vs. empirical MLE across context frequency buckets."""
    bucket_cuts = {"character": (1000, 10000), "word": (50, 500)}
    rows, summaries = [], {}

    for name, d in datasets.items():
        counts = d["counts"]
        row_totals = counts.sum(axis=1)
        p_mle, seen = mle_transition_matrix(counts)
        p_soft = trained_gd[name].predict_probs()
        nz = counts > 0
        mle_train_nll = float(-np.sum(counts[nz] * np.log(p_mle[nz])) / row_totals.sum())
        soft_train_nll = trained_gd[name].evaluate_nll(d["x_train"], d["y_train"])
        soft_val_nll = trained_gd[name].evaluate_nll(d["x_val"], d["y_val"])

        lo, hi = bucket_cuts[name]
        s_ids = np.where(seen)[0]
        buckets = [
            (f"rare (1-{lo})", s_ids[row_totals[s_ids] <= lo]),
            (f"medium ({lo+1}-{hi})", s_ids[(row_totals[s_ids] > lo) & (row_totals[s_ids] <= hi)]),
            (f"frequent (>{hi})", s_ids[row_totals[s_ids] > hi]),
        ]
        for b_name, cids in buckets:
            if len(cids) == 0:
                continue
            weights = row_totals[cids] / row_totals[cids].sum()
            tv = 0.5 * np.sum(np.abs(p_mle[cids] - p_soft[cids]), axis=1)
            kl = np.array([float(np.sum(p_mle[c][p_mle[c] > 0] * np.log(p_mle[c][p_mle[c] > 0] / p_soft[c][p_mle[c] > 0]))) for c in cids])
            rows.append({
                "tokenizer": name, "context_bucket": b_name, "num_contexts": int(len(cids)),
                "weighted_tv_dist": float(np.sum(weights * tv)), "weighted_kl_nats": float(np.sum(weights * kl)),
                "mean_tv_dist": float(np.mean(tv)), "mean_kl_nats": float(np.mean(kl)),
            })

        zero_mask = seen[:, None] & (counts == 0)
        summaries[name] = {
            "mle_train_nll": mle_train_nll, "softmax_train_nll": soft_train_nll,
            "train_nll_gap": soft_train_nll - mle_train_nll, "mle_val_nll": "inf",
            "mle_val_zero_rate": float(np.mean(counts[d["x_val"], d["y_val"]] == 0)),
            "softmax_val_nll": soft_val_nll,
            "mean_prob_on_zero_pairs": float(np.mean(p_soft[zero_mask])),
            "max_prob_on_zero_pairs": float(np.max(p_soft[zero_mask])),
            "min_prob_on_zero_pairs": float(np.min(p_soft[zero_mask])),
            "max_abs_logit": float(np.max(np.abs(trained_gd[name].W))),
        }
    return rows, summaries


def run_temp_and_smoothing(datasets, trained_gd):
    """Run temperature scaling sweep and label smoothing sweep."""
    temp_rows, best_temps, ls_rows = [], {}, []
    for name, d in datasets.items():
        tok_rows = []
        for temp in TEMPERATURES:
            val_nll = trained_gd[name].evaluate_nll(d["x_val"], d["y_val"], temperature=temp)
            probs = trained_gd[name].predict_probs(temperature=temp)
            ent = -np.sum(probs * np.log(np.maximum(probs, 1e-300)), axis=1)
            row = {"tokenizer": name, "temperature": temp, "val_nll": val_nll, "val_ppl": math.exp(val_nll), "mean_pred_entropy_nats": float(np.mean(ent[d["x_val"]]))}
            temp_rows.append(row)
            tok_rows.append(row)
        best_temps[name] = min(tok_rows, key=lambda r: r["val_nll"])

        lr, steps = GD_CONFIGS[name]
        seen_mask = d["counts"].sum(axis=1) > 0
        for eps in SMOOTHING_EPSILONS:
            m = SoftmaxBigramModel(d["vocab_size"])
            m.fit_gd(d["counts"], lr=lr, num_steps=steps, label_smoothing=eps, record_every=steps)
            s_loss, _ = m.loss_and_grad_from_counts(d["counts"], label_smoothing=eps)
            val_nll = m.evaluate_nll(d["x_val"], d["y_val"])
            ls_rows.append({
                "tokenizer": name, "label_smoothing": eps, "smoothed_train_loss": s_loss,
                "unsmoothed_train_nll": m.evaluate_nll(d["x_train"], d["y_train"]),
                "unsmoothed_val_nll": val_nll, "val_ppl": math.exp(val_nll),
                "max_abs_logit": float(np.max(np.abs(m.W))), "min_seen_row_prob": float(np.min(m.predict_probs()[seen_mask])),
            })
    return temp_rows, best_temps, ls_rows


def plot_results(spectra, histories, mle_rows, mle_summaries, temp_rows, ls_rows):
    """Save the 5 Section 3 figures."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label in ("frequent", "medium", "rare"):
        eigs = np.maximum(np.sort(spectra[label]["eigs_trained"])[::-1][:-1], 1e-16)
        ax.plot(np.arange(1, len(eigs) + 1), eigs, "o-", markersize=3, label=f"{label} ({spectra[label]['token']})")
    ax.set_yscale("log")
    ax.set(xlabel="Eigenvalue index (excluding λ_min = 0)", ylabel="Eigenvalue (log scale)", title="Character Row-Hessian Spectra")
    ax.legend()
    save_fig(fig, OUT_DIR / "hessian_spectrum.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, name in zip(axes, ("character", "word")):
        for (tok, opt), info in histories.items():
            if tok != name:
                continue
            hist = info["history"]
            if opt == "gd":
                pts = [h for h in hist if h["step"] <= 40]
                ax.plot([h["step"] for h in pts], [h["val_nll"] for h in pts], "k-", lw=2, label=f"GD (lr={info['lr']})")
            else:
                ax.plot([h["epoch"] for h in hist], [h["val_nll"] for h in hist], "o--", label=f"SGD B={info['batch_size']} (lr={info['lr']})")
        ax.axhline(mle_summaries[name]["softmax_val_nll"], color="gray", ls=":", label="Long GD val NLL")
        ax.set(xlabel="Passes over training data", ylabel="Validation NLL (nats)", xlim=(0, 20), title=f"{name.capitalize()} GD vs. SGD")
        ax.legend(fontsize=8)
    save_fig(fig, OUT_DIR / "gd_vs_sgd.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ("character", "word")):
        sub = [r for r in mle_rows if r["tokenizer"] == name]
        ax.bar([r["context_bucket"].replace(" (", "\n(") for r in sub], [r["weighted_kl_nats"] for r in sub])
        ax.set(xlabel="Context frequency bucket", ylabel="Weighted KL(MLE || Softmax) (nats)", title=f"{name.capitalize()} Gap to MLE")
    save_fig(fig, OUT_DIR / "mle_comparison.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for name in ("character", "word"):
        sub = [r for r in temp_rows if r["tokenizer"] == name]
        ts = [r["temperature"] for r in sub]
        ax1.plot(ts, [r["val_nll"] for r in sub], "o-", label=name.capitalize())
        ax2.plot(ts, [r["mean_pred_entropy_nats"] for r in sub], "o-", label=name.capitalize())
    for ax in (ax1, ax2):
        ax.axvline(1.0, color="gray", ls="--", lw=1)
        ax.legend()
    ax1.set(xlabel="Temperature T", ylabel="Validation NLL (nats)", title="Validation NLL vs. Temperature")
    ax2.set(xlabel="Temperature T", ylabel="Mean predictive entropy (nats)", title="Entropy vs. Temperature")
    save_fig(fig, OUT_DIR / "temperature_scaling.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for name in ("character", "word"):
        sub = [r for r in ls_rows if r["tokenizer"] == name]
        eps = [r["label_smoothing"] for r in sub]
        ax1.plot(eps, [r["unsmoothed_val_nll"] for r in sub], "o-", label=name.capitalize())
        ax2.plot(eps, [r["max_abs_logit"] for r in sub], "o-", label=name.capitalize())
    ax1.set(xlabel="Label smoothing ε", ylabel="Unsmoothed Val NLL (nats)", title="Val NLL vs. Label Smoothing")
    ax2.set(xlabel="Label smoothing ε", ylabel="Max |W[i, j]|", title="Logit Magnitude vs. Label Smoothing")
    ax1.legend()
    ax2.legend()
    save_fig(fig, OUT_DIR / "label_smoothing.png")


def main():
    datasets = prepare_datasets()
    grad_check = run_grad_check(datasets["character"])
    trained_gd, gd_sgd_rows, histories = run_gd_vs_sgd(datasets)
    hess_rows, spectra, toy_hess = run_hessian_inspection(datasets["character"], trained_gd["character"])
    mle_rows, mle_summaries = run_mle_comparison(datasets, trained_gd)
    temp_rows, best_temps, ls_rows = run_temp_and_smoothing(datasets, trained_gd)

    for fname, rows in [
        ("hessian_inspection.csv", hess_rows), ("gd_vs_sgd.csv", gd_sgd_rows),
        ("mle_comparison.csv", mle_rows), ("temperature_scaling.csv", temp_rows),
        ("label_smoothing.csv", ls_rows),
    ]:
        save_csv(OUT_DIR / fname, rows)

    plot_results(spectra, histories, mle_rows, mle_summaries, temp_rows, ls_rows)

    save_json(OUT_DIR / "summary.json", {
        "seed": SEED,
        "max_word_vocab": MAX_WORD_VOCAB,
        "datasets": {k: {"vocab_size": d["vocab_size"], "train_pairs": len(d["x_train"]), "val_pairs": len(d["x_val"]), "train_unk_rate": d["train_unk_rate"], "val_unk_rate": d["val_unk_rate"]} for k, d in datasets.items()},
        "gradient_check": grad_check,
        "hessian_toy_v5": toy_hess,
        "hessian_char_rows": hess_rows,
        "mle_comparison": mle_summaries,
        "best_temperatures": best_temps,
        "label_smoothing": ls_rows,
    })
    print(f"Grad check max abs err: V=5 {grad_check['small_v5_max_abs_err']:.2e}, Char V=68 {grad_check['char_v68_max_abs_err']:.2e}")
    print(f"Saved all Section 3 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
