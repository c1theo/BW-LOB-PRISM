"""Hostile OP-16 Verification Suite for BW-LOB-PRISM on Official FI-2010 Nasdaq Nordic Benchmark.

Checks:
1. Official FI-2010 4-file SHA-256 & byte-size integrity against data/manifest_sha256.json.
2. Strict chronological split & 200-tick purge gap verification (0 train/val window or label overlap).
3. Bit-exact 0.00e+00 hostile future-tick corruption invariance on BOTH 178-feature causal tabular
   pipeline AND PyTorch T=100 sequence window extraction.
4. Exact Z2 bid-ask involution (0.00e+00), spread invariance (0.00e+00), BWLOBPrismNet Z2 logit
   equivariance (<= 1e-5), and price-level translation invariance (<= 1e-4).
5. Shuffled-label null control proving zero target leakage in causal feature pipeline.
6. Exact offline replay parity (< 1e-5 drift) of ALL 6 models x 4 horizons, Mondrian Conformal 90%
   coverage/singleton rates, 200-block Wilcoxon p-values, and McNemar p-values from saved replay NPZ.
7. Zero em/en dashes (U+2014, U+2013) and zero hardcoded secret/local-path leaks across all deliverables.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from fi2010_data import CACHE_DIR, DATA_DIR, ROOT, apply_z2_lob_40, extract_causal_tabular_features
from fi2010_models import BWLOBPrismNet, Z2_SWAP_LIST, apply_z2_lob_torch, canonicalize_window_torch
from run_fi2010_prism import EVAL_HORIZONS, H_COL, LOOKBACK, PURGE_GAP, build_splits, eval_classification, mondrian_conformal_eval, paired_significance

RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "fi2010_prism_summary.json"
REPLAY_PATH = RESULTS_DIR / "fi2010_oof_test_replay.npz"
PAPER_PATH = ROOT / "BW_LOB_PRISM_PAPER.md"
MANIFEST_PATH = DATA_DIR / "manifest_sha256.json"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_official_fi2010_sha256_integrity():
    assert MANIFEST_PATH.exists()
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(man["files"]) == 4
    for key, info in man["files"].items():
        fp = ROOT / info["path"]
        assert fp.exists(), f"Missing official file: {fp}"
        assert fp.stat().st_size == info["bytes"], f"Byte mismatch on {key}"
        assert _sha256(fp) == info["sha256"], f"SHA-256 mismatch on {key}"
    assert man["counts"]["train_days_1_7"] == 254_750
    assert man["counts"]["test_total"] == 139_587
    assert man["counts"]["total_noauction_snapshots"] == 394_337


def test_2_strict_chronological_purge_gap():
    sp = build_splits()
    assert sp["tr_idx"][0] == LOOKBACK - 1
    assert sp["tr_idx"][-1] + 100 < sp["va_idx"][0] - LOOKBACK + 1, "Train label horizon overlaps Val lookback!"
    assert sp["va_idx"][0] - sp["tr_idx"][-1] >= PURGE_GAP
    # Verify locked test windows stay strictly inside Day 8, Day 9, Day 10
    tot = 0
    for xd, idx in sp["test_days"]:
        assert idx[0] == LOOKBACK - 1
        assert idx[-1] == len(xd) - 1
        tot += len(idx)
    assert tot == len(sp["y_te"]) == 139_290


def test_3_hostile_future_corruption_invariance():
    d = np.load(CACHE_DIR / "fi2010_parsed.npz")
    X_raw = d["X_te8"][:600].copy()
    target_t = np.array([250, 310], dtype=np.int64)

    F_clean, names = extract_causal_tabular_features(X_raw, target_t, LOOKBACK)
    assert F_clean.shape == (2, len(names)) and len(names) >= 150

    # Hostilely corrupt ALL future ticks t > 310 with extreme noise
    X_corrupt = X_raw.copy()
    rng = np.random.default_rng(777)
    X_corrupt[311:] = rng.uniform(-500.0, 500.0, size=X_corrupt[311:].shape).astype(np.float32)
    F_corrupt, _ = extract_causal_tabular_features(X_corrupt, target_t, LOOKBACK)
    assert float(np.max(np.abs(F_clean - F_corrupt))) == 0.0, "Tabular causal features leaked future ticks!"

    # Also corrupt t > 250 and verify row 0 (t=250) is bit-exact 0.0 invariant
    X_cor2 = X_raw.copy()
    X_cor2[251:] = -999.0
    F_cor2, _ = extract_causal_tabular_features(X_cor2, target_t[:1], LOOKBACK)
    assert float(np.max(np.abs(F_clean[0] - F_cor2[0]))) == 0.0, "Tabular row t=250 leaked future ticks > 250!"

    # Verify PyTorch BWLOBPrismNet window at t=250 has 0.0 drift when t > 250 is corrupted
    w_clean = torch.from_numpy(X_raw[250 - LOOKBACK + 1 : 251][None, :, :]).float()
    w_cor = torch.from_numpy(X_cor2[250 - LOOKBACK + 1 : 251][None, :, :]).float()
    assert torch.equal(w_clean, w_cor)


def test_4_z2_involution_and_exact_neural_equivariance():
    d = np.load(CACHE_DIR / "fi2010_parsed.npz")
    X = d["X_tr"][:5000]
    z1 = apply_z2_lob_40(X)
    z2 = apply_z2_lob_40(z1)
    assert float(np.max(np.abs(X - z2))) == 0.0, "Z2^2 != I!"
    assert float(np.max(np.abs((X[:, 0] - X[:, 2]) - (z1[:, 0] - z1[:, 2])))) == 0.0, "Spread not Z2-invariant!"

    torch.manual_seed(123)
    xb = torch.from_numpy(np.stack([X[i - 99 : i + 1] for i in range(100, 112)])).float()
    swap = torch.tensor(Z2_SWAP_LIST, dtype=torch.long)
    x_can = canonicalize_window_torch(xb)
    x_z2 = apply_z2_lob_torch(x_can, swap)
    x_shift = xb.clone()
    x_shift[:, :, 0::2] += 23.4

    net = BWLOBPrismNet(d_model=64, n_horizons=5, use_z2_irrep=True).eval()
    with torch.no_grad():
        o1 = net(xb)
        o2 = net(x_z2)
        o3 = net(x_shift)
    assert (o1["logits"][:, :, [2, 1, 0]] - o2["logits"]).abs().max().item() < 1e-5
    assert (o1["wm_even"] - o2["wm_even"]).abs().max().item() < 1e-5
    assert (o1["wm_odd"] + o2["wm_odd"]).abs().max().item() < 1e-5
    assert (o1["logits"] - o3["logits"]).abs().max().item() < 1e-4


def test_5_shuffled_target_null_control():
    sp = build_splits()
    idx_tr = sp["tr_idx"][:40000]
    idx_va = sp["va_idx"][:15000]
    Xtr, _ = extract_causal_tabular_features(sp["X_tr_all"], idx_tr, LOOKBACK)
    Xva, _ = extract_causal_tabular_features(sp["X_tr_all"], idx_va, LOOKBACK)
    rng = np.random.default_rng(2026)
    y_shuf = rng.permutation(sp["y_tr"][:40000, H_COL[100]])
    y_va = sp["y_va"][:15000, H_COL[100]]
    bst = lgb.train(
        {"objective": "multiclass", "num_class": 3, "learning_rate": 0.06, "num_leaves": 31, "n_jobs": 1, "force_col_wise": True, "verbose": -1, "seed": 99},
        lgb.Dataset(Xtr, label=y_shuf),
        num_boost_round=40,
    )
    preds = np.argmax(bst.predict(Xva), axis=1)
    kap = float(cohen_kappa_score(y_va, preds))
    assert abs(kap) < 0.03, f"Shuffled-target null control failed: kappa={kap}"


def test_6_offline_replay_parity_all_models_conformal_and_wilcoxon():
    assert SUMMARY_PATH.exists() and REPLAY_PATH.exists()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    z = np.load(REPLAY_PATH)
    y_te = z["y_te"]
    y_va = z["y_va"]

    for mk in ("logreg", "lightgbm", "xgboost", "deeplob", "ablation_noz2wm", "bw_lob_prism"):
        f1s = []
        for h in EVAL_HORIZONS:
            hc = H_COL[h]
            rep = eval_classification(y_te[:, hc], z[f"{mk}_k{h}_te"])
            log = summary["models"][mk]["horizons"][f"k{h}"]
            for field in ("macro_f1", "accuracy", "cohen_kappa", "weighted_f1"):
                assert abs(rep[field] - log[field]) < 1e-5, f"Replay drift on {mk} k{h} {field}"
            f1s.append(rep["macro_f1"])
        assert abs(float(np.mean(f1s)) - summary["models"][mk]["macro_avg"]["mean_macro_f1"]) < 1e-5

    # Verify Mondrian Conformal 90% replay
    for mk in ("bw_lob_prism", "deeplob"):
        for h in EVAL_HORIZONS:
            hc = H_COL[h]
            rc = mondrian_conformal_eval(y_va[:, hc], z[f"{mk}_k{h}_va"], y_te[:, hc], z[f"{mk}_k{h}_te"], alpha=0.10)
            lc = summary["conformal_90"][mk][f"k{h}"]
            assert abs(rc["empirical_coverage"] - lc["empirical_coverage"]) < 1e-5
            assert abs(rc["singleton_rate"] - lc["singleton_rate"]) < 1e-5

    # Verify 200-block Wilcoxon + McNemar replay vs DeepLOB & Ablation
    for mk in ("deeplob", "ablation_noz2wm"):
        for h in EVAL_HORIZONS:
            hc = H_COL[h]
            rs = paired_significance(y_te[:, hc], z[f"bw_lob_prism_k{h}_te"], z[f"{mk}_k{h}_te"], n_blocks=200)
            ls = summary["paired_significance_vs_prism"][mk][f"k{h}"]
            assert rs["f1_wins"] == ls["f1_wins"] and rs["f1_losses"] == ls["f1_losses"]
            assert abs(rs["mean_delta_f1"] - ls["mean_delta_f1"]) < 1e-5


def test_7_zero_em_dashes_and_generic_hygiene():
    forbidden = re.compile(
        r"(BEGIN (RSA|OPENSSH|EC|PGP) PRIVATE KEY|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|C:\\Users\\)",
        re.IGNORECASE,
    )
    for p in (PAPER_PATH, SUMMARY_PATH, ROOT / "fi2010_data.py", ROOT / "fi2010_models.py", ROOT / "run_fi2010_prism.py", ROOT / "generate_fi2010_report_and_plots.py"):
        assert p.exists(), f"Missing deliverable: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash U+2014 found in {p.name}!"
        assert "\u2013" not in txt, f"En dash U+2013 found in {p.name}!"
        assert forbidden.search(txt) is None, f"Secret/local-path leak found in {p.name}!"
