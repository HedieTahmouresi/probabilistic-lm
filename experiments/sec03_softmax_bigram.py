"""Section 3: Trainable V x V Softmax bigram model (grad check, GD/SGD, Hessian, MLE, Temp, LS)."""

import math
from pathlib import Path
import numpy as np

from common import load_shakespeare, plt, save_csv, save_fig, save_json
from probabilistic_lm.softmax_bigram import (
    SoftmaxBigramModel, bigram_count_matrix, extract_bigram_pairs,
    full_hessian, mle_transition_matrix, numerical_gradient, row_hessian,
)
from probabilistic_lm.tokenization import UNK_ID

OUT_DIR = Path("results/section3")
SEED = 42
MAX_WORD_VOCAB = 1000
# GD step sizes sit safely below 2 / (0.5 * max_i c_i / N): 26.38 (char), 10.87 (word).
GD_CONFIGS = {"character": (20.0, 1000), "word": (8.0, 400)}
SGD_CONFIGS = {"character": [(64, 1.0, 5), (512, 4.0, 5), (4096, 12.0, 5)], "word": [(64, 1.0, 3), (512, 4.0, 3), (4096, 8.0, 3)]}
TEMPERATURES = [0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
SMOOTHING_EPSILONS = [0.0, 0.01, 0.05, 0.1, 0.2]


def check_grad(vocab_size, w_init, loss_and_grad_fn, indices=None):
    model = SoftmaxBigramModel(vocab_size)
    model.W = w_init.copy()
    _, ana = loss_and_grad_fn(model)

    def loss_only(w_mat):
        model.W = w_mat
        return loss_and_grad_fn(model)[0]

    num = numerical_gradient(loss_only, w_init, indices=indices)
    if indices is not None:
        r, c = zip(*indices)
        ana, num = ana[r, c], num[r, c]
    diff = np.abs(ana - num)
    return float(np.max(diff)), float(np.max(diff / np.maximum(1e-12, np.abs(ana) + np.abs(num))))


def main():
    raw = load_shakespeare(max_word_vocab=MAX_WORD_VOCAB)
    datasets, dataset_summary = {}, {}
    for name in ("character", "word"):
        d = raw[name]
        x_tr, y_tr = extract_bigram_pairs(d["train"])
        x_va, y_va = extract_bigram_pairs(d["val"])
        v = len(d["vocab"])
        datasets[name] = {
            "vocab": d["vocab"], "vocab_size": v, "x_train": x_tr, "y_train": y_tr,
            "x_val": x_va, "y_val": y_va, "counts": bigram_count_matrix(x_tr, y_tr, v),
        }
        dataset_summary[name] = {
            "vocab_size": v, "train_pairs": len(x_tr), "val_pairs": len(x_va),
            "train_unk_rate": float(np.mean([t == UNK_ID for p in d["train"] for t in p])),
            "val_unk_rate": float(np.mean([t == UNK_ID for p in d["val"] for t in p])),
            "train_target_unk_rate": float(np.mean(y_tr == UNK_ID)),
            "val_target_unk_rate": float(np.mean(y_va == UNK_ID)),
        }

    # 1. Analytical vs. numerical gradient check (V=5 toy and 12 coords on char V=68)
    rng = np.random.default_rng(SEED)
    x_s, y_s = rng.integers(0, 5, size=40), rng.integers(0, 5, size=40)
    small_abs, small_rel = check_grad(5, rng.normal(0.0, 0.5, (5, 5)), lambda m: m.loss_and_grad(x_s, y_s))
    v_char, char_counts = datasets["character"]["vocab_size"], datasets["character"]["counts"]
    coords = [(int(i), int(j)) for i, j in rng.integers(0, v_char, size=(12, 2))]
    char_abs, char_rel = check_grad(
        v_char, rng.normal(0.0, 0.3, (v_char, v_char)), lambda m: m.loss_and_grad_from_counts(char_counts), indices=coords
    )
    grad_check = {
        "small_v5_max_abs_err": small_abs, "small_v5_max_rel_err": small_rel,
        "char_v68_checked_coords": len(coords), "char_v68_max_abs_err": char_abs, "char_v68_max_rel_err": char_rel,
    }
    print(f"Grad check max abs err: V=5 {small_abs:.2e}, Char V={v_char} {char_abs:.2e}")

    # 2. Full-batch GD vs. mini-batch SGD
    trained_gd, gd_sgd_rows, opt_runs = {}, [], []
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, name in zip(axes, ("character", "word")):
        d = datasets[name]
        val_pairs = (d["x_val"], d["y_val"])
        gd_lr, gd_steps = GD_CONFIGS[name]
        gd = SoftmaxBigramModel(d["vocab_size"])
        gd_hist = gd.fit_gd(d["counts"], lr=gd_lr, num_steps=gd_steps, val_pairs=val_pairs, record_every=1)
        trained_gd[name] = gd

        runs = [("full_batch_gd", len(d["x_train"]), gd_lr, gd_steps, gd_hist)]
        for bs, sgd_lr, epochs in SGD_CONFIGS[name]:
            sgd = SoftmaxBigramModel(d["vocab_size"])
            hist = sgd.fit_sgd(d["x_train"], d["y_train"], lr=sgd_lr, epochs=epochs, batch_size=bs, seed=SEED, val_pairs=val_pairs)
            runs.append((f"sgd_b{bs}", bs, sgd_lr, epochs, hist))

        for opt, bs, lr_val, passes, hist in runs:
            for h in hist:
                gd_sgd_rows.append({"tokenizer": name, "optimizer": opt, "batch_size": bs, "lr": lr_val, "epoch": h["epoch"], "steps": h["steps"], "train_nll": h["train_nll"], "val_nll": h["val_nll"]})
            opt_runs.append({"tokenizer": name, "optimizer": opt, "batch_size": bs, "lr": lr_val, "passes": passes, "updates": hist[-1]["steps"], "final_train_nll": hist[-1]["train_nll"], "final_val_nll": hist[-1]["val_nll"]})
            print(f"[{name}] {opt} (lr={lr_val}): train={hist[-1]['train_nll']:.4f}, val={hist[-1]['val_nll']:.4f}")
            pts = [h for h in hist if h["epoch"] <= 20] if opt == "full_batch_gd" else hist
            label = f"GD (lr={lr_val})" if opt == "full_batch_gd" else f"SGD B={bs} (lr={lr_val})"
            ax.plot([h["epoch"] for h in pts], [h["val_nll"] for h in pts], "k-" if opt == "full_batch_gd" else "o--", label=label)

        ax.axhline(gd_hist[-1]["val_nll"], color="gray", ls=":", label=f"GD step {gd_steps} val NLL")
        ax.set(xlabel="Passes over training data", ylabel="Validation NLL (nats)", xlim=(0, 20), title=f"{name.capitalize()} GD vs. SGD")
        ax.legend(fontsize=8)
    save_csv(OUT_DIR / "gd_vs_sgd.csv", gd_sgd_rows)
    save_fig(fig, OUT_DIR / "gd_vs_sgd.png")

    # 3. Hessian curvature inspection (global bounds, 3 char rows, and V=5 toy full Hessian)
    global_bounds = {}
    for name, d in datasets.items():
        totals = d["counts"].sum(axis=1)
        top_id = int(np.argmax(totals))
        max_w = float(totals[top_id] / totals.sum())
        global_bounds[name] = {"max_token": repr(d["vocab"].id_to_token[top_id]), "max_count": int(totals[top_id]), "max_row_weight": max_w, "safe_lr_bound": 2.0 / (0.5 * max_w)}

    row_totals = char_counts.sum(axis=1)
    seen_ids = np.where(row_totals > 0)[0]
    seen_sorted = seen_ids[np.argsort(-row_totals[seen_ids])]
    picks = [("frequent", int(seen_sorted[0])), ("medium", int(seen_sorted[len(seen_sorted) // 2])), ("rare", int(seen_sorted[-1]))]

    hess_rows = []
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, cid in picks:
        w = float(row_totals[cid] / row_totals.sum())
        eigs_u = np.linalg.eigvalsh(row_hessian(np.zeros(v_char), weight=w))
        eigs_t = np.linalg.eigvalsh(row_hessian(trained_gd["character"].W[cid], weight=w))
        tok_str = repr(datasets["character"]["vocab"].id_to_token[cid])
        pos = eigs_t[eigs_t > 1e-12 * eigs_t[-1]]
        hess_rows.append({
            "context_group": label, "token": tok_str, "count": int(row_totals[cid]), "weight_ci_over_N": w,
            "lam_min_uniform": float(eigs_u[0]), "lam_max_uniform": float(eigs_u[-1]),
            "lam_min_trained": float(eigs_t[0]), "lam_max_trained": float(eigs_t[-1]),
            "bound_half_weight": 0.5 * w, "safe_lr_bound_row": 2.0 / (0.5 * w),
            "nonzero_cond_ratio": float(eigs_t[-1] / pos[0]) if len(pos) > 0 else math.inf,
        })
        eigs_plot = np.maximum(np.sort(eigs_t)[::-1][:-1], 1e-16)
        ax.plot(np.arange(1, len(eigs_plot) + 1), eigs_plot, "o-", markersize=3, label=f"{label} ({tok_str})")
    ax.set(yscale="log", xlabel=r"Eigenvalue index (excluding $\lambda_{\min} = 0$)", ylabel="Eigenvalue (log scale)", title="Character Row-Hessian Spectra")
    ax.legend()
    save_csv(OUT_DIR / "hessian_inspection.csv", hess_rows)
    save_fig(fig, OUT_DIR / "hessian_spectrum.png")

    rng_toy = np.random.default_rng(SEED)
    c_toy = bigram_count_matrix(rng_toy.integers(0, 5, 100), rng_toy.integers(0, 5, 100), 5)
    eigs_toy = np.linalg.eigvalsh(full_hessian(rng_toy.normal(0.0, 0.5, (5, 5)), c_toy))
    toy_hess = {"vocab_size": 5, "matrix_shape": [25, 25], "lam_min": float(eigs_toy[0]), "lam_max": float(eigs_toy[-1]), "num_zero_eigvals": int(np.sum(np.abs(eigs_toy) < 1e-10)), "is_psd": bool(eigs_toy[0] >= -1e-12)}

    # 4. Trained Softmax bigram vs. empirical MLE across context frequency buckets
    bucket_cuts = {"character": (1000, 10000), "word": (50, 500)}
    mle_rows, mle_summaries = [], {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ("character", "word")):
        d = datasets[name]
        counts, totals = d["counts"], d["counts"].sum(axis=1)
        p_mle, seen = mle_transition_matrix(counts)
        p_soft = trained_gd[name].predict_probs()
        mle_tr_nll = float(-np.sum(counts[counts > 0] * np.log(p_mle[counts > 0])) / totals.sum())
        soft_tr_nll = trained_gd[name].evaluate_nll(d["x_train"], d["y_train"])
        soft_va_nll = trained_gd[name].evaluate_nll(d["x_val"], d["y_val"])

        lo, hi = bucket_cuts[name]
        s_ids = np.where(seen)[0]
        buckets = [
            (f"rare (1-{lo})", s_ids[totals[s_ids] <= lo]),
            (f"medium ({lo + 1}-{hi})", s_ids[(totals[s_ids] > lo) & (totals[s_ids] <= hi)]),
            (f"frequent (>{hi})", s_ids[totals[s_ids] > hi]),
        ]
        sub_rows = []
        for bname, cids in buckets:
            if len(cids) == 0:
                continue
            w = totals[cids] / totals[cids].sum()
            pm, ps = p_mle[cids], p_soft[cids]
            tv = 0.5 * np.sum(np.abs(pm - ps), axis=1)
            kl_terms = np.zeros_like(pm)
            kl_terms[pm > 0] = pm[pm > 0] * np.log(pm[pm > 0] / ps[pm > 0])
            kl = np.sum(kl_terms, axis=1)
            row = {
                "tokenizer": name, "context_bucket": bname, "num_contexts": int(len(cids)),
                "train_pair_share": float(totals[cids].sum() / totals.sum()), "val_pair_share": float(np.mean(np.isin(d["x_val"], cids))),
                "weighted_tv_dist": float(np.sum(w * tv)), "weighted_kl_nats": float(np.sum(w * kl)), "mean_tv_dist": float(np.mean(tv)), "mean_kl_nats": float(np.mean(kl)),
            }
            mle_rows.append(row)
            sub_rows.append(row)

        zmask = seen[:, None] & (counts == 0)
        mle_summaries[name] = {
            "mle_train_nll": mle_tr_nll, "softmax_train_nll": soft_tr_nll, "train_nll_gap": soft_tr_nll - mle_tr_nll,
            "mle_val_nll": "inf", "mle_val_zero_rate": float(np.mean(counts[d["x_val"], d["y_val"]] == 0)),
            "softmax_val_nll": soft_va_nll, "frequent_train_pair_share": sub_rows[-1]["train_pair_share"],
            "frequent_val_pair_share": sub_rows[-1]["val_pair_share"],
            "mean_prob_on_zero_pairs": float(np.mean(p_soft[zmask])), "max_prob_on_zero_pairs": float(np.max(p_soft[zmask])),
            "min_prob_on_zero_pairs": float(np.min(p_soft[zmask])), "max_abs_logit": float(np.max(np.abs(trained_gd[name].W))),
        }
        ax.bar([r["context_bucket"].replace(" (", "\n(") for r in sub_rows], [r["weighted_kl_nats"] for r in sub_rows])
        ax.set(xlabel="Context frequency bucket", ylabel="Weighted KL(MLE || Softmax) (nats)", title=f"{name.capitalize()} Gap to MLE")
    save_csv(OUT_DIR / "mle_comparison.csv", mle_rows)
    save_fig(fig, OUT_DIR / "mle_comparison.png")

    # 5. Temperature scaling and label smoothing sweeps
    temp_rows, best_temps, ls_rows = [], {}, []
    fig_t, (at1, at2) = plt.subplots(1, 2, figsize=(10, 4))
    fig_l, (al1, al2) = plt.subplots(1, 2, figsize=(10, 4))
    for name, d in datasets.items():
        tok_temps, tok_ls = [], []
        for temp in TEMPERATURES:
            val_nll = trained_gd[name].evaluate_nll(d["x_val"], d["y_val"], temperature=temp)
            probs = trained_gd[name].predict_probs(temperature=temp)
            row_ent = -np.sum(probs * np.log(np.maximum(probs, 1e-300)), axis=1)
            tok_temps.append({"tokenizer": name, "temperature": temp, "val_nll": val_nll, "val_ppl": math.exp(val_nll), "mean_pred_entropy_nats": float(np.mean(row_ent[d["x_val"]]))})
        temp_rows.extend(tok_temps)
        best_temps[name] = min(tok_temps, key=lambda r: r["val_nll"])
        at1.plot(TEMPERATURES, [r["val_nll"] for r in tok_temps], "o-", label=name.capitalize())
        at2.plot(TEMPERATURES, [r["mean_pred_entropy_nats"] for r in tok_temps], "o-", label=name.capitalize())

        lr, steps = GD_CONFIGS[name]
        seen_mask = d["counts"].sum(axis=1) > 0
        for eps in SMOOTHING_EPSILONS:
            m = SoftmaxBigramModel(d["vocab_size"])
            m.fit_gd(d["counts"], lr=lr, num_steps=steps, label_smoothing=eps, record_every=steps)
            sm_loss, _ = m.loss_and_grad_from_counts(d["counts"], label_smoothing=eps)
            val_nll = m.evaluate_nll(d["x_val"], d["y_val"])
            tok_ls.append({
                "tokenizer": name, "label_smoothing": eps, "smoothed_train_loss": sm_loss,
                "unsmoothed_train_nll": m.evaluate_nll(d["x_train"], d["y_train"]), "unsmoothed_val_nll": val_nll,
                "val_ppl": math.exp(val_nll), "max_abs_logit": float(np.max(np.abs(m.W))),
                "min_seen_row_prob": float(np.min(m.predict_probs()[seen_mask])),
            })
        ls_rows.extend(tok_ls)
        al1.plot(SMOOTHING_EPSILONS, [r["unsmoothed_val_nll"] for r in tok_ls], "o-", label=name.capitalize())
        al2.plot(SMOOTHING_EPSILONS, [r["max_abs_logit"] for r in tok_ls], "o-", label=name.capitalize())

    save_csv(OUT_DIR / "temperature_scaling.csv", temp_rows)
    save_csv(OUT_DIR / "label_smoothing.csv", ls_rows)
    for ax in (at1, at2):
        ax.axvline(1.0, color="gray", ls="--", lw=1)
        ax.legend()
    at1.set(xlabel="Temperature T", ylabel="Validation NLL (nats)", title="Validation NLL vs. Temperature")
    at2.set(xlabel="Temperature T", ylabel="Mean predictive entropy (nats)", title="Entropy vs. Temperature")
    save_fig(fig_t, OUT_DIR / "temperature_scaling.png")

    for ax in (al1, al2):
        ax.legend()
    al1.set(xlabel=r"Label smoothing $\varepsilon$", ylabel="Unsmoothed Val NLL (nats)", title="Val NLL vs. Label Smoothing")
    al2.set(xlabel=r"Label smoothing $\varepsilon$", ylabel="Max |W[i, j]|", title="Logit Magnitude vs. Label Smoothing")
    save_fig(fig_l, OUT_DIR / "label_smoothing.png")

    save_json(OUT_DIR / "summary.json", {
        "seed": SEED, "max_word_vocab": MAX_WORD_VOCAB, "datasets": dataset_summary, "gradient_check": grad_check,
        "hessian_global_bounds": global_bounds, "hessian_toy_v5": toy_hess, "hessian_char_rows": hess_rows,
        "optimization_runs": opt_runs, "mle_comparison": mle_summaries, "best_temperatures": best_temps, "label_smoothing": ls_rows,
    })
    print(f"Saved all Section 3 outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
