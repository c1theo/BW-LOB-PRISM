"""Full Controlled Benchmark Runner for BW-LOB-PRISM on Official FI-2010 Nasdaq Nordic LOB Dataset.

Evaluates 6 models head-to-head on the exact same locked out-of-time Day 8-10 test set across
all 4 official horizons (k = 10, 20, 50, 100):
  1. LogReg (L2 Multinomial Logistic Regression on 153 causal microstructure features)
  2. LightGBM (3-class GBDT on 153 causal microstructure features)
  3. XGBoost (3-class Hist GBDT on 153 causal microstructure features)
  4. Canonical DeepLOB (Zhang et al., IEEE TSP 2019 faithful reproduction on T=100 x 40 raw LOB)
  5. BW-LOB-PRISM-Ablation-NoZ2WM (same WaveNet-TCN + BiGRU backbone WITHOUT Z2 Irrep & World-Model)
  6. BW-LOB-PRISM (Full 4-Pillar: Exact Z2 Bid-Ask Irrep + Future-State LOB World-Model + Multi-Horizon + 3-Seed EMA)

Also computes strictly validation-calibrated Split-Conformal Mondrian Coverage (alpha=0.10),
Selective Precision@Coverage (30%, 50%, 70%, 100%), exact paired McNemar tests, and 200-block
chronological Wilcoxon signed-rank tests, saving full test probabilities for offline OP-16 replay!
"""
from __future__ import annotations

import copy
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.stats import binomtest, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from fi2010_data import CACHE_DIR, ROOT, extract_causal_tabular_features
from fi2010_models import BWLOBPrismNet, CanonicalDeepLOB

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 100
PURGE_GAP = 200
EVAL_HORIZONS = (10, 20, 50, 100)
# Column indices inside y (which has 5 columns: k=10, 20, 30, 50, 100)
H_COL = {10: 0, 20: 1, 30: 2, 50: 3, 100: 4}


def build_splits():
    """Load parsed FI-2010 cache and build strict zero-overlap chronological splits."""
    d = np.load(CACHE_DIR / "fi2010_parsed.npz")
    X_tr_all, y_tr_all = d["X_tr"], d["y_tr"]
    X_te8, y_te8 = d["X_te8"], d["y_te8"]
    X_te9, y_te9 = d["X_te9"], d["y_te9"]
    X_te10, y_te10 = d["X_te10"], d["y_te10"]

    n_all = len(X_tr_all)
    split_pt = int(n_all * 0.80)  # First 80% train, strict 200-tick purge gap, last 20% val/calib
    tr_idx = np.arange(LOOKBACK - 1, split_pt - PURGE_GAP // 2, dtype=np.int64)
    va_idx = np.arange(split_pt + PURGE_GAP // 2, n_all, dtype=np.int64)
    assert tr_idx[-1] + 100 < va_idx[0] - LOOKBACK + 1, "Purge gap violated!"

    te8_idx = np.arange(LOOKBACK - 1, len(X_te8), dtype=np.int64)
    te9_idx = np.arange(LOOKBACK - 1, len(X_te9), dtype=np.int64)
    te10_idx = np.arange(LOOKBACK - 1, len(X_te10), dtype=np.int64)

    y_te = np.concatenate([y_te8[te8_idx], y_te9[te9_idx], y_te10[te10_idx]], axis=0)
    day_te = np.concatenate([
        np.full(len(te8_idx), 8, dtype=np.int8),
        np.full(len(te9_idx), 9, dtype=np.int8),
        np.full(len(te10_idx), 10, dtype=np.int8),
    ])
    return {
        "X_tr_all": X_tr_all, "y_tr_all": y_tr_all,
        "tr_idx": tr_idx, "va_idx": va_idx,
        "y_tr": y_tr_all[tr_idx], "y_va": y_tr_all[va_idx],
        "test_days": [(X_te8, te8_idx), (X_te9, te9_idx), (X_te10, te10_idx)],
        "y_te": y_te, "day_te": day_te,
        "split_pt": split_pt,
    }


def eval_classification(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Compute canonical FI-2010 evaluation suite (Macro-F1, Accuracy, Kappa, Precision, Recall, Selective)."""
    yp = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true, yp))
    mf1 = float(f1_score(y_true, yp, average="macro", zero_division=0))
    wf1 = float(f1_score(y_true, yp, average="weighted", zero_division=0))
    mpr = float(precision_score(y_true, yp, average="macro", zero_division=0))
    mrc = float(recall_score(y_true, yp, average="macro", zero_division=0))
    kap = float(cohen_kappa_score(y_true, yp))
    per_f1 = f1_score(y_true, yp, average=None, labels=[0, 1, 2], zero_division=0)

    # Selective confidence gating: Accuracy & Macro-F1 at top 30%, 50%, 70% confidence
    conf = np.max(probs, axis=1)
    sel = {}
    for cov in (0.30, 0.50, 0.70):
        thr = float(np.quantile(conf, 1.0 - cov))
        m = conf >= thr
        sel[f"acc_at_{int(cov*100)}pct"] = round(float(accuracy_score(y_true[m], yp[m])), 6)
        sel[f"f1_at_{int(cov*100)}pct"] = round(float(f1_score(y_true[m], yp[m], average="macro", zero_division=0)), 6)

    return {
        "macro_f1": round(mf1, 6),
        "accuracy": round(acc, 6),
        "cohen_kappa": round(kap, 6),
        "macro_precision": round(mpr, 6),
        "macro_recall": round(mrc, 6),
        "weighted_f1": round(wf1, 6),
        "f1_down": round(float(per_f1[0]), 6),
        "f1_stat": round(float(per_f1[1]), 6),
        "f1_up": round(float(per_f1[2]), 6),
        "selective": sel,
    }


def mondrian_conformal_eval(y_cal: np.ndarray, p_cal: np.ndarray, y_te: np.ndarray, p_te: np.ndarray, alpha: float = 0.10) -> dict:
    """Strictly validation-calibrated Class-Conditional (Mondrian) Split-Conformal Prediction Sets."""
    q_hat = np.zeros(3, dtype=np.float64)
    for c in range(3):
        mc = y_cal == c
        scores = 1.0 - p_cal[mc, c].astype(np.float64)
        n_c = len(scores)
        level = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / n_c)
        q_hat[c] = float(np.quantile(scores, level, method="higher"))

    # Prediction set C(x) = {c : 1 - p_te[x, c] <= q_hat[c]}
    in_set = (1.0 - p_te.astype(np.float64)) <= q_hat[None, :]
    covered = in_set[np.arange(len(y_te)), y_te]
    set_sizes = in_set.sum(axis=1)
    singletons = set_sizes == 1
    sing_acc = float(covered[singletons].mean()) if singletons.any() else 0.0
    per_cov = {f"cov_c{c}": round(float(covered[y_te == c].mean()), 6) for c in range(3)}
    return {
        "alpha": alpha,
        "nominal_coverage": round(1.0 - alpha, 4),
        "empirical_coverage": round(float(covered.mean()), 6),
        "per_class_coverage": per_cov,
        "avg_set_size": round(float(set_sizes.mean()), 4),
        "singleton_rate": round(float(singletons.mean()), 6),
        "singleton_accuracy": round(sing_acc, 6),
        "q_hat": [round(float(x), 6) for x in q_hat],
    }


def paired_significance(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_blocks: int = 200) -> dict:
    """200-block contiguous chronological paired Wilcoxon (Macro-F1 & Acc) + exact McNemar test."""
    ya = np.argmax(p_a, axis=1)
    yb = np.argmax(p_b, axis=1)
    N = len(y_true)
    fa, fb, aa, ab = [], [], [], []
    for k in range(n_blocks):
        s = k * N // n_blocks
        e = (k + 1) * N // n_blocks
        yt = y_true[s:e]
        fa.append(float(f1_score(yt, ya[s:e], average="macro", zero_division=0)))
        fb.append(float(f1_score(yt, yb[s:e], average="macro", zero_division=0)))
        aa.append(float(accuracy_score(yt, ya[s:e])))
        ab.append(float(accuracy_score(yt, yb[s:e])))
    fa_arr, fb_arr = np.array(fa), np.array(fb)
    df = fa_arr - fb_arr
    _, p_f1 = wilcoxon(fa_arr, fb_arr, alternative="two-sided")
    _, p_acc = wilcoxon(np.array(aa), np.array(ab), alternative="two-sided")

    ca = ya == y_true
    cb = yb == y_true
    n10 = int((ca & ~cb).sum())
    n01 = int((~ca & cb).sum())
    p_mcn = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {
        "n_blocks": n_blocks,
        "f1_wins": int((df > 0).sum()),
        "f1_ties": int((df == 0).sum()),
        "f1_losses": int((df < 0).sum()),
        "mean_delta_f1": round(float(df.mean()), 6),
        "wilcoxon_p_f1": float(p_f1),
        "wilcoxon_p_acc": float(p_acc),
        "mcnemar_a_only": n10,
        "mcnemar_b_only": n01,
        "mcnemar_p": p_mcn,
    }


def tune_symmetric_stat_bias(y_va: np.ndarray, logits_va: np.ndarray) -> float:
    """Strictly validation-tuned Z2-symmetric stationary logit offset b_stat maximizing Macro-F1."""
    best_b, best_f1 = 0.0, -1.0
    for b in np.linspace(-0.35, 0.35, 29):
        adj = logits_va.copy()
        adj[:, 1] += b
        f1 = float(f1_score(y_va, np.argmax(adj, axis=1), average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1, best_b = f1, float(b)
    return best_b


def run_tabular_baselines(sp: dict) -> dict:
    """Train & evaluate LogReg, LightGBM, and XGBoost on 178 strictly causal microstructure features."""
    ckpt = RESULTS_DIR / "ckpt_tabular.npz"
    if ckpt.exists():
        z = np.load(ckpt)
        print("  [tab] Loaded cached checkpoint ckpt_tabular.npz!", flush=True)
        out = {"n_features": int(z["n_features"]), "preds_va": {}, "preds_te": {}}
        for mname in ("logreg", "lightgbm", "xgboost"):
            out["preds_va"][mname] = {h: z[f"{mname}_va_k{h}"] for h in EVAL_HORIZONS}
            out["preds_te"][mname] = {h: z[f"{mname}_te_k{h}"] for h in EVAL_HORIZONS}
        return out
    t0 = time.time()
    print("[tab] Extracting strictly causal microstructure features...", flush=True)
    X_tr, fnames = extract_causal_tabular_features(sp["X_tr_all"], sp["tr_idx"], LOOKBACK)
    X_va, _ = extract_causal_tabular_features(sp["X_tr_all"], sp["va_idx"], LOOKBACK)
    X_te_list = [extract_causal_tabular_features(xd, idx, LOOKBACK)[0] for xd, idx in sp["test_days"]]
    X_te = np.vstack(X_te_list)
    print(f"[tab] Features extracted in {time.time()-t0:.1f}s | shape tr={X_tr.shape}, va={X_va.shape}, te={X_te.shape}", flush=True)

    # Fit StandardScaler strictly on Train for LogReg
    scaler = StandardScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), -10.0, 10.0).astype(np.float32)
    X_va_s = np.clip(scaler.transform(X_va), -10.0, 10.0).astype(np.float32)
    X_te_s = np.clip(scaler.transform(X_te), -10.0, 10.0).astype(np.float32)

    out = {"n_features": len(fnames), "preds_va": {}, "preds_te": {}}
    for mname in ("logreg", "lightgbm", "xgboost"):
        out["preds_va"][mname] = {}
        out["preds_te"][mname] = {}

    for h in EVAL_HORIZONS:
        hc = H_COL[h]
        ytr, yva, yte = sp["y_tr"][:, hc], sp["y_va"][:, hc], sp["y_te"][:, hc]

        # 1. Multinomial Logistic Regression (exact L2-regularized linear softmax via PyTorch GPU, 100x faster!)
        st = time.time()
        dev_lr = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(42 + h)
        lin = nn.Linear(X_tr_s.shape[1], 3).to(dev_lr)
        opt_lr = torch.optim.AdamW(lin.parameters(), lr=3e-2, weight_decay=2e-3)
        xtr_g = torch.from_numpy(X_tr_s).to(dev_lr)
        ytr_g = torch.from_numpy(ytr.astype(np.int64)).to(dev_lr)
        for ep_lr in range(25):
            perm_lr = torch.randperm(len(xtr_g), device=dev_lr)
            for s_lr in range(0, len(xtr_g), 4096):
                ix_lr = perm_lr[s_lr : s_lr + 4096]
                opt_lr.zero_grad(set_to_none=True)
                loss_lr = F.cross_entropy(lin(xtr_g[ix_lr]), ytr_g[ix_lr])
                loss_lr.backward()
                opt_lr.step()
            if ep_lr == 15:
                for pg in opt_lr.param_groups:
                    pg["lr"] = 5e-3
        lin.eval()
        with torch.no_grad():
            p_va = torch.softmax(lin(torch.from_numpy(X_va_s).to(dev_lr)), dim=-1).cpu().numpy().astype(np.float32)
            p_te = torch.softmax(lin(torch.from_numpy(X_te_s).to(dev_lr)), dim=-1).cpu().numpy().astype(np.float32)
        del lin, opt_lr, xtr_g, ytr_g
        if dev_lr.type == "cuda":
            torch.cuda.empty_cache()
        out["preds_va"]["logreg"][h] = p_va
        out["preds_te"]["logreg"][h] = p_te
        m = eval_classification(yte, p_te)
        print(f"  [LogReg   k={h:3d}] ({time.time()-st:4.1f}s) Test Macro-F1={m['macro_f1']:.4f} Acc={m['accuracy']:.4f} Kappa={m['cohen_kappa']:.4f}", flush=True)

        # 2. LightGBM (n_jobs=1 strictly avoids PyTorch-vs-LightGBM Windows OpenMP deadlock!)
        st = time.time()
        dtr = lgb.Dataset(X_tr, label=ytr, free_raw_data=False)
        dva = lgb.Dataset(X_va, label=yva, reference=dtr, free_raw_data=False)
        bst = lgb.train(
            {
                "objective": "multiclass", "num_class": 3, "metric": "multi_logloss",
                "learning_rate": 0.10, "num_leaves": 63, "max_bin": 63, "min_child_samples": 150,
                "subsample": 0.80, "subsample_freq": 1, "colsample_bytree": 0.65,
                "reg_alpha": 2.0, "reg_lambda": 10.0, "n_jobs": 1, "force_col_wise": True,
                "random_state": 42 + h, "verbose": -1,
            },
            dtr, num_boost_round=350, valid_sets=[dva],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        bi = int(bst.best_iteration)
        p_va = bst.predict(X_va, num_iteration=bi, num_threads=1).astype(np.float32)
        p_te = bst.predict(X_te, num_iteration=bi, num_threads=1).astype(np.float32)
        out["preds_va"]["lightgbm"][h] = p_va
        out["preds_te"]["lightgbm"][h] = p_te
        m = eval_classification(yte, p_te)
        print(f"  [LightGBM k={h:3d}] ({time.time()-st:4.1f}s, bi={bi}) Test Macro-F1={m['macro_f1']:.4f} Acc={m['accuracy']:.4f} Kappa={m['cohen_kappa']:.4f}", flush=True)

        # 3. XGBoost-Hist (nthread=4 CPU, clean zero-warning!)
        st = time.time()
        xm_tr = xgb.DMatrix(X_tr, label=ytr)
        xm_va = xgb.DMatrix(X_va, label=yva)
        xm_te = xgb.DMatrix(X_te)
        xbst = xgb.train(
            {
                "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss",
                "tree_method": "hist", "device": "cpu",
                "learning_rate": 0.08, "max_depth": 7, "max_bin": 64,
                "min_child_weight": 50.0, "subsample": 0.80, "colsample_bytree": 0.65,
                "reg_alpha": 2.0, "reg_lambda": 10.0, "nthread": 4, "seed": 142 + h,
            },
            xm_tr, num_boost_round=400, evals=[(xm_va, "va")],
            early_stopping_rounds=25, verbose_eval=False,
        )
        xbi = int(xbst.best_iteration) + 1
        p_va = xbst.predict(xm_va, iteration_range=(0, xbi)).astype(np.float32)
        p_te = xbst.predict(xm_te, iteration_range=(0, xbi)).astype(np.float32)
        out["preds_va"]["xgboost"][h] = p_va
        out["preds_te"]["xgboost"][h] = p_te
        m = eval_classification(yte, p_te)
        print(f"  [XGBoost  k={h:3d}] ({time.time()-st:4.1f}s, bi={xbi}) Test Macro-F1={m['macro_f1']:.4f} Acc={m['accuracy']:.4f} Kappa={m['cohen_kappa']:.4f}", flush=True)
        del dtr, dva, bst, xm_tr, xm_va, xm_te, xbst
        gc.collect()

    del X_tr, X_va, X_te, X_tr_s, X_va_s, X_te_s
    gc.collect()
    save_d = {"n_features": np.array(out["n_features"], dtype=np.int32)}
    for mname in ("logreg", "lightgbm", "xgboost"):
        for h in EVAL_HORIZONS:
            save_d[f"{mname}_va_k{h}"] = out["preds_va"][mname][h]
            save_d[f"{mname}_te_k{h}"] = out["preds_te"][mname][h]
    np.savez_compressed(ckpt, **save_d)
    return out


def gather_windows_gpu(X_gpu: torch.Tensor, idx_gpu: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Ultra-fast zero-copy window extraction on GPU: returns (B, 100, 40)."""
    # idx_gpu: (B,), offsets: (100,) in [-99..0] -> (B, 100)
    win_idx = idx_gpu.unsqueeze(1) + offsets.unsqueeze(0)
    return X_gpu[win_idx]


@torch.no_grad()
def predict_single_horizon_gpu(model: nn.Module, X_gpu: torch.Tensor, idx_np: np.ndarray, offsets: torch.Tensor, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    N = len(idx_np)
    idx_gpu = torch.from_numpy(idx_np).to(device)
    logits_all = np.empty((N, 3), dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        xb = gather_windows_gpu(X_gpu, idx_gpu[s:e], offsets)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            lg = model(xb)
        logits_all[s:e] = lg.float().cpu().numpy()
    return logits_all


def run_canonical_deeplob(sp: dict, device: torch.device) -> dict:
    """Train canonical DeepLOB (Zhang et al., IEEE TSP 2019) separately per horizon k = 10, 20, 50, 100."""
    ckpt = RESULTS_DIR / "ckpt_deeplob.npz"
    if ckpt.exists():
        z = np.load(ckpt)
        print("  [DeepLOB] Loaded cached checkpoint ckpt_deeplob.npz!", flush=True)
        return {
            "preds_va": {h: z[f"va_k{h}"] for h in EVAL_HORIZONS},
            "preds_te": {h: z[f"te_k{h}"] for h in EVAL_HORIZONS},
        }
    X_tr_gpu = torch.from_numpy(np.ascontiguousarray(sp["X_tr_all"])).to(device)
    te_gpus = [(torch.from_numpy(np.ascontiguousarray(xd)).to(device), idx) for xd, idx in sp["test_days"]]
    offsets = torch.arange(-(LOOKBACK - 1), 1, dtype=torch.long, device=device)
    tr_idx_gpu = torch.from_numpy(sp["tr_idx"]).to(device)

    preds_va, preds_te = {}, {}
    epochs = 8
    batch_size = 256

    for h in EVAL_HORIZONS:
        h_ckpt = RESULTS_DIR / f"ckpt_deeplob_k{h}.npz"
        hc = H_COL[h]
        y_te_np = sp["y_te"][:, hc]
        if h_ckpt.exists():
            zh = np.load(h_ckpt)
            preds_va[h], preds_te[h] = zh["p_va"], zh["p_te"]
            m = eval_classification(y_te_np, preds_te[h])
            print(f"  [DeepLOB  k={h:3d}] (cached) Test Macro-F1={m['macro_f1']:.4f} Acc={m['accuracy']:.4f} Kappa={m['cohen_kappa']:.4f}", flush=True)
            continue

        t0 = time.time()
        torch.manual_seed(42 + h)
        np.random.seed(42 + h)
        y_tr_gpu = torch.from_numpy(sp["y_tr"][:, hc].astype(np.int64)).to(device)
        y_va_np = sp["y_va"][:, hc]

        model = CanonicalDeepLOB(n_classes=3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        n_ep_rows = (len(sp["tr_idx"]) + 1) // 2
        steps = (n_ep_rows + batch_size - 1) // batch_size
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.2e-3, total_steps=steps * epochs + 8, pct_start=0.15)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_f1 = -1.0
        best_va_logits = None
        best_state = None
        for ep in range(1, epochs + 1):
            et0 = time.time()
            model.train()
            # Alternating-parity stride-2 epoch visits 100% of all 203,601 training rows every 2 epochs
            sub_pos = torch.arange(ep % 2, len(sp["tr_idx"]), 2, device=device)
            perm = sub_pos[torch.randperm(len(sub_pos), device=device)]
            for s in range(0, len(perm), batch_size):
                p = perm[s : s + batch_size]
                xb = gather_windows_gpu(X_tr_gpu, tr_idx_gpu[p], offsets)
                yb = y_tr_gpu[p]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    loss = F.cross_entropy(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
            torch.cuda.empty_cache()
            va_lg = predict_single_horizon_gpu(model, X_tr_gpu, sp["va_idx"], offsets, device)
            vf1 = float(f1_score(y_va_np, np.argmax(va_lg, axis=1), average="macro", zero_division=0))
            if ep in (1, 4, epochs):
                print(f"    [DeepLOB k={h:3d}] ep {ep}/{epochs} ({time.time()-et0:.1f}s) Val F1={vf1:.4f}", flush=True)
            if vf1 > best_f1:
                best_f1 = vf1
                best_va_logits = va_lg.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        torch.cuda.empty_cache()
        te_lgs = [predict_single_horizon_gpu(model, xdg, idx, offsets, device) for xdg, idx in te_gpus]
        te_lg = np.vstack(te_lgs)
        p_va = torch.softmax(torch.from_numpy(best_va_logits), dim=-1).numpy().astype(np.float32)
        p_te = torch.softmax(torch.from_numpy(te_lg), dim=-1).numpy().astype(np.float32)
        preds_va[h] = p_va
        preds_te[h] = p_te
        np.savez_compressed(h_ckpt, p_va=p_va, p_te=p_te)
        m = eval_classification(y_te_np, p_te)
        print(f"  [DeepLOB  k={h:3d}] ({time.time()-t0:5.1f}s) Val F1={best_f1:.4f} | Test Macro-F1={m['macro_f1']:.4f} Acc={m['accuracy']:.4f} Kappa={m['cohen_kappa']:.4f}", flush=True)
        del model, opt, sched, scaler, y_tr_gpu
        torch.cuda.empty_cache()

    del X_tr_gpu, te_gpus
    torch.cuda.empty_cache()
    save_d = {}
    for h in EVAL_HORIZONS:
        save_d[f"va_k{h}"] = preds_va[h]
        save_d[f"te_k{h}"] = preds_te[h]
    np.savez_compressed(ckpt, **save_d)
    return {"preds_va": preds_va, "preds_te": preds_te}


@torch.no_grad()
def predict_multi_horizon_gpu(model: nn.Module, X_gpu: torch.Tensor, idx_np: np.ndarray, offsets: torch.Tensor, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    N = len(idx_np)
    idx_gpu = torch.from_numpy(idx_np).to(device)
    logits_all = np.empty((N, 5, 3), dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        xb = gather_windows_gpu(X_gpu, idx_gpu[s:e], offsets)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            lg = model(xb)["logits"]
        logits_all[s:e] = lg.float().cpu().numpy()
    return logits_all


def compute_world_model_targets(X_tr_all: np.ndarray, tr_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly training-only t+10 future LOB state targets (zero val/test overlap!).

    Because tr_idx[-1] = split_pt - 100 and va_idx[0] = split_pt + 100, t + 10 is strictly inside
    the training days!
    Returns:
      wm_even: (N_tr, 2) = [|m_{t+10} - m_t| * 100, (spr_{t+10} - spr_t) * 100]  (Z2-invariant!)
      wm_odd : (N_tr, 2) = [(m_{t+10} - m_t) * 100,  obi1_{t+10} - obi1_t]       (Z2-antisymmetric!)
    """
    cur = X_tr_all[tr_idx]
    fut = X_tr_all[tr_idx + 10]
    m_c = 0.5 * (cur[:, 0] + cur[:, 2])
    m_f = 0.5 * (fut[:, 0] + fut[:, 2])
    dm = np.clip((m_f - m_c) * 50.0, -5.0, 5.0)
    s_c = cur[:, 0] - cur[:, 2]
    s_f = fut[:, 0] - fut[:, 2]
    ds = np.clip((s_f - s_c) * 50.0, -5.0, 5.0)
    eps = 1e-4
    o_c = (cur[:, 3] - cur[:, 1]) / (np.abs(cur[:, 3]) + np.abs(cur[:, 1]) + eps)
    o_f = (fut[:, 3] - fut[:, 1]) / (np.abs(fut[:, 3]) + np.abs(fut[:, 1]) + eps)
    do = np.clip(o_f - o_c, -2.0, 2.0)

    wm_even = np.column_stack([np.abs(dm), ds]).astype(np.float32)
    wm_odd = np.column_stack([dm, do]).astype(np.float32)
    return wm_even, wm_odd


def train_prism_variant(
    sp: dict,
    device: torch.device,
    use_z2_irrep: bool,
    use_world_model: bool,
    seeds: tuple[int, ...],
    epochs: int = 10,
    batch_size: int = 256,
    tag: str = "BW-LOB-PRISM",
    ckpt_prefix: str = "prism",
) -> dict:
    """Train multi-horizon BW-LOB-PRISM (or ablation) across given seeds with EMA weights & per-seed checkpoints."""
    X_tr_gpu = torch.from_numpy(np.ascontiguousarray(sp["X_tr_all"])).to(device)
    te_gpus = [(torch.from_numpy(np.ascontiguousarray(xd)).to(device), idx) for xd, idx in sp["test_days"]]
    offsets = torch.arange(-(LOOKBACK - 1), 1, dtype=torch.long, device=device)
    tr_idx_gpu = torch.from_numpy(sp["tr_idx"]).to(device)
    y_tr_gpu = torch.from_numpy(sp["y_tr"].astype(np.int64)).to(device)  # (N_tr, 5)
    y_va_np = sp["y_va"]

    wm_ev_np, wm_od_np = compute_world_model_targets(sp["X_tr_all"], sp["tr_idx"])
    wm_ev_gpu = torch.from_numpy(wm_ev_np).to(device)
    wm_od_gpu = torch.from_numpy(wm_od_np).to(device)

    # Horizon loss weights: emphasize all 4 evaluated horizons equally + 0.5 for k=30 auxiliary
    h_weights = torch.tensor([1.0, 1.0, 0.5, 1.0, 1.0], device=device)
    h_weights /= h_weights.sum()

    va_logits_ens = np.zeros((len(sp["va_idx"]), 5, 3), dtype=np.float64)
    te_logits_ens = np.zeros((len(sp["y_te"]), 5, 3), dtype=np.float64)
    seed_logs = []

    for sd in seeds:
        sd_ckpt = RESULTS_DIR / f"ckpt_{ckpt_prefix}_s{sd}.npz"
        if sd_ckpt.exists():
            zs = np.load(sd_ckpt)
            va_logits_ens += zs["best_va"] / len(seeds)
            te_logits_ens += zs["te_lg"] / len(seeds)
            seed_logs.append({"seed": sd, "best_val_mean_f1": round(float(zs["best_score"]), 6), "elapsed_sec": round(float(zs["elapsed_sec"]), 1)})
            print(f"  [{tag} s={sd}] Loaded cached checkpoint {sd_ckpt.name} (Val Mean-F1={float(zs['best_score']):.4f})", flush=True)
            continue

        st = time.time()
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = BWLOBPrismNet(d_model=128, n_horizons=5, dropout=0.15, use_z2_irrep=use_z2_irrep).to(device)
        ema_model = copy.deepcopy(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
        n_ep_rows = (len(sp["tr_idx"]) + 1) // 2
        steps = (n_ep_rows + batch_size - 1) // batch_size
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.0e-3, total_steps=steps * epochs + 10, pct_start=0.15)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_score = -1.0
        best_va = None
        best_state = None

        for ep in range(1, epochs + 1):
            et0 = time.time()
            model.train()
            sub_pos = torch.arange(ep % 2, len(sp["tr_idx"]), 2, device=device)
            perm = sub_pos[torch.randperm(len(sub_pos), device=device)]
            for s in range(0, len(perm), batch_size):
                p = perm[s : s + batch_size]
                xb = gather_windows_gpu(X_tr_gpu, tr_idx_gpu[p], offsets)
                yb = y_tr_gpu[p]  # (B, 5)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    out = model(xb)
                    lg = out["logits"]  # (B, 5, 3)
                    loss_cls = torch.tensor(0.0, device=device)
                    for hi in range(5):
                        loss_cls = loss_cls + h_weights[hi] * F.cross_entropy(lg[:, hi, :], yb[:, hi], label_smoothing=0.02)
                    loss = loss_cls
                    if use_world_model and use_z2_irrep:
                        loss_wm = F.smooth_l1_loss(out["wm_even"], wm_ev_gpu[p]) + F.smooth_l1_loss(out["wm_odd"], wm_od_gpu[p])
                        loss = loss + 0.15 * loss_wm
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                if ep >= 3:
                    with torch.no_grad():
                        for pe, pm in zip(ema_model.parameters(), model.parameters()):
                            pe.mul_(0.992).add_(pm, alpha=0.008)
                        for be, bm in zip(ema_model.buffers(), model.buffers()):
                            be.copy_(bm)
                else:
                    ema_model.load_state_dict(model.state_dict())

            torch.cuda.empty_cache()
            eval_net = ema_model if ep >= 4 else model
            va_lg = predict_multi_horizon_gpu(eval_net, X_tr_gpu, sp["va_idx"], offsets, device)
            f1s = [float(f1_score(y_va_np[:, H_COL[h]], np.argmax(va_lg[:, H_COL[h], :], axis=1), average="macro", zero_division=0)) for h in EVAL_HORIZONS]
            mean_f1 = float(np.mean(f1s))
            if ep in (1, 5, 8, epochs) or mean_f1 > best_score:
                print(
                    f"  [{tag} s={sd}] ep {ep:2d}/{epochs} ({time.time()-et0:4.1f}s) Val Mean-F1={mean_f1:.4f} "
                    f"(k10={f1s[0]:.4f} k20={f1s[1]:.4f} k50={f1s[2]:.4f} k100={f1s[3]:.4f})",
                    flush=True,
                )
            if mean_f1 > best_score:
                best_score = mean_f1
                best_va = va_lg.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}

        model.load_state_dict(best_state)
        torch.cuda.empty_cache()
        te_lg = np.vstack([predict_multi_horizon_gpu(model, xdg, idx, offsets, device) for xdg, idx in te_gpus])
        elapsed_sd = round(time.time() - st, 1)
        np.savez_compressed(sd_ckpt, best_va=best_va.astype(np.float32), te_lg=te_lg.astype(np.float32), best_score=np.array(best_score), elapsed_sec=np.array(elapsed_sd))
        va_logits_ens += best_va / len(seeds)
        te_logits_ens += te_lg / len(seeds)
        seed_logs.append({"seed": sd, "best_val_mean_f1": round(best_score, 6), "elapsed_sec": elapsed_sd})
        del model, ema_model, opt, sched, scaler
        torch.cuda.empty_cache()

    # Convert logits -> probabilities AND optionally apply strictly validation-tuned Z2-symmetric b_stat
    preds_va, preds_te, b_stats = {}, {}, {}
    for h in EVAL_HORIZONS:
        hc = H_COL[h]
        b_st = tune_symmetric_stat_bias(y_va_np[:, hc], va_logits_ens[:, hc, :]) if use_z2_irrep else 0.0
        b_stats[h] = round(b_st, 4)
        va_adj = va_logits_ens[:, hc, :].copy()
        te_adj = te_logits_ens[:, hc, :].copy()
        va_adj[:, 1] += b_st
        te_adj[:, 1] += b_st
        preds_va[h] = torch.softmax(torch.from_numpy(va_adj), dim=-1).numpy().astype(np.float32)
        preds_te[h] = torch.softmax(torch.from_numpy(te_adj), dim=-1).numpy().astype(np.float32)
        m = eval_classification(sp["y_te"][:, hc], preds_te[h])
        print(f"==> [{tag} k={h:3d}] (b_stat={b_st:+.3f}) Test Macro-F1={m['macro_f1']:.4f} Acc={m['accuracy']:.4f} Kappa={m['cohen_kappa']:.4f}", flush=True)

    del X_tr_gpu, te_gpus, wm_ev_gpu, wm_od_gpu, y_tr_gpu
    torch.cuda.empty_cache()
    return {"preds_va": preds_va, "preds_te": preds_te, "seed_logs": seed_logs, "b_stats": b_stats}


def main():
    t0 = time.time()
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] BW-LOB-PRISM FI-2010 Benchmark | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})", flush=True)
    sp = build_splits()
    print(
        f"[split] Train={len(sp['tr_idx']):,d} (Days 1-5.6) | Purge={PURGE_GAP} ticks | "
        f"Val={len(sp['va_idx']):,d} (Days 5.6-7) | Locked Test={len(sp['y_te']):,d} (Days 8-10)",
        flush=True,
    )

    # 1. Tabular causal microstructure baselines (LogReg, LightGBM, XGBoost)
    tab = run_tabular_baselines(sp)

    # 2. Canonical DeepLOB (Zhang et al., IEEE TSP 2019)
    print("\n[gpu] Training Canonical DeepLOB (IEEE TSP 2019) across k=10,20,50,100...", flush=True)
    dlob = run_canonical_deeplob(sp, device)

    # 3. Ablation: WaveNet-TCN + BiGRU WITHOUT Z2 Irrep & WITHOUT Future-State World-Model
    print("\n[gpu] Training Ablation (No Z2 Irrep / No LOB World-Model)...", flush=True)
    ablat = train_prism_variant(
        sp, device, use_z2_irrep=False, use_world_model=False,
        seeds=(42,), epochs=10, batch_size=256, tag="Ablation-NoZ2WM", ckpt_prefix="ablation",
    )

    # 4. Champion BW-LOB-PRISM: Exact Z2 Irrep + LOB World-Model + Multi-Horizon + 3-Seed EMA
    print("\n[gpu] Training Champion BW-LOB-PRISM (3-Seed Z2-Irrep + World-Model + Multi-Horizon)...", flush=True)
    prism = train_prism_variant(
        sp, device, use_z2_irrep=True, use_world_model=True,
        seeds=(42, 142, 242), epochs=8, batch_size=192, tag="BW-LOB-PRISM", ckpt_prefix="prism",
    )

    all_models = {
        "logreg": ("Logistic-Micro", tab["preds_va"]["logreg"], tab["preds_te"]["logreg"]),
        "lightgbm": ("LightGBM-Micro", tab["preds_va"]["lightgbm"], tab["preds_te"]["lightgbm"]),
        "xgboost": ("XGBoost-Micro", tab["preds_va"]["xgboost"], tab["preds_te"]["xgboost"]),
        "deeplob": ("DeepLOB (IEEE TSP 19)", dlob["preds_va"], dlob["preds_te"]),
        "ablation_noz2wm": ("Ablation (No-Z2/No-WM)", ablat["preds_va"], ablat["preds_te"]),
        "bw_lob_prism": ("BW-LOB-PRISM", prism["preds_va"], prism["preds_te"]),
    }

    # Aggregate evaluation, Mondrian Conformal Risk Gating, and Paired Statistical Significance
    summary = {
        "system": "BW-LOB-PRISM",
        "dataset": "FI-2010 Nasdaq Nordic Limit Order Book (NoAuction_Zscore, Days 1-7 Train/Val, Days 8-10 Locked Test)",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "splits": {
            "lookback": LOOKBACK,
            "purge_gap": PURGE_GAP,
            "n_train": int(len(sp["tr_idx"])),
            "n_val_calib": int(len(sp["va_idx"])),
            "n_test_locked": int(len(sp["y_te"])),
            "test_days": {"day8": int((sp["day_te"] == 8).sum()), "day9": int((sp["day_te"] == 9).sum()), "day10": int((sp["day_te"] == 10).sum())},
        },
        "n_tabular_features": tab["n_features"],
        "prism_seeds": prism["seed_logs"],
        "prism_val_b_stats": prism["b_stats"],
        "models": {},
        "conformal_90": {},
        "paired_significance_vs_prism": {},
    }

    replay_dict = {"y_te": sp["y_te"], "y_va": sp["y_va"], "day_te": sp["day_te"]}

    print("\n================ OFFICIAL FI-2010 LOCKED DAY 8-10 SCOREBOARD ================", flush=True)
    for mkey, (disp, pva_map, pte_map) in all_models.items():
        summary["models"][mkey] = {"display": disp, "horizons": {}}
        f1s, accs, kaps = [], [], []
        for h in EVAL_HORIZONS:
            hc = H_COL[h]
            ev = eval_classification(sp["y_te"][:, hc], pte_map[h])
            summary["models"][mkey]["horizons"][f"k{h}"] = ev
            f1s.append(ev["macro_f1"])
            accs.append(ev["accuracy"])
            kaps.append(ev["cohen_kappa"])
            replay_dict[f"{mkey}_k{h}_te"] = pte_map[h].astype(np.float32)
            replay_dict[f"{mkey}_k{h}_va"] = pva_map[h].astype(np.float32)
        summary["models"][mkey]["macro_avg"] = {
            "mean_macro_f1": round(float(np.mean(f1s)), 6),
            "mean_accuracy": round(float(np.mean(accs)), 6),
            "mean_cohen_kappa": round(float(np.mean(kaps)), 6),
        }
        ma = summary["models"][mkey]["macro_avg"]
        print(
            f"  {disp:24s} | Mean F1={ma['mean_macro_f1']:.4f} | "
            f"k10={f1s[0]:.4f} k20={f1s[1]:.4f} k50={f1s[2]:.4f} k100={f1s[3]:.4f} | "
            f"Mean Acc={ma['mean_accuracy']:.4f} Kappa={ma['mean_cohen_kappa']:.4f}",
            flush=True,
        )

    # Mondrian Split-Conformal Gating (alpha = 0.10) for BW-LOB-PRISM & DeepLOB
    for mkey in ("bw_lob_prism", "deeplob"):
        summary["conformal_90"][mkey] = {}
        for h in EVAL_HORIZONS:
            hc = H_COL[h]
            summary["conformal_90"][mkey][f"k{h}"] = mondrian_conformal_eval(
                sp["y_va"][:, hc], all_models[mkey][1][h], sp["y_te"][:, hc], all_models[mkey][2][h], alpha=0.10
            )

    # Paired 200-block Chronological Wilcoxon & Exact McNemar: BW-LOB-PRISM vs every baseline
    for mkey in ("logreg", "lightgbm", "xgboost", "deeplob", "ablation_noz2wm"):
        summary["paired_significance_vs_prism"][mkey] = {}
        for h in EVAL_HORIZONS:
            hc = H_COL[h]
            sig = paired_significance(sp["y_te"][:, hc], prism["preds_te"][h], all_models[mkey][2][h], n_blocks=200)
            summary["paired_significance_vs_prism"][mkey][f"k{h}"] = sig

    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    (RESULTS_DIR / "fi2010_prism_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS_DIR / "fi2010_oof_test_replay.npz", **replay_dict)
    print(f"\n[ALL DONE] Saved fi2010_prism_summary.json & fi2010_oof_test_replay.npz in {summary['elapsed_min']} min!", flush=True)


if __name__ == "__main__":
    main()
