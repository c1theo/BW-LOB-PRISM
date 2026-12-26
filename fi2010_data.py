"""Official FI-2010 Nasdaq Nordic Limit Order Book Data Pipeline, SHA-256 Pinner & Causal Microstructure Features.

Canonical Split (Ntakaris et al. 2018; Zhang et al. DeepLOB IEEE TSP 2019):
  - Source: BenchmarkDatasets/NoAuction/1.NoAuction_Zscore (CF_7..CF_9)
  - Train/Val (Days 1-7): Train_Dst_NoAuction_ZScore_CF_7.txt
      Chronologically partitioned into first 80% Train and last 20% Validation/Calibration
      with a strict 100-tick purge gap around the boundary (ZERO window or horizon overlap!).
  - Locked Out-of-Time Test (Days 8, 9, 10):
      Test_Dst_NoAuction_ZScore_CF_7.txt (Day 8)
      Test_Dst_NoAuction_ZScore_CF_8.txt (Day 9)
      Test_Dst_NoAuction_ZScore_CF_9.txt (Day 10)
      Windows of length T=100 are constructed strictly inside each day file (NEVER crossing day boundaries!).

Official FI-2010 Row Layout (149 rows x N snapshots in raw text):
  - Rows 0..39: 10 LOB levels x 4 values per level:
      (AskPrice_1, AskVol_1, BidPrice_1, BidVol_1, ..., AskPrice_10, AskVol_10, BidPrice_10, BidVol_10)
  - Rows 144..148: Exact mid-price trend labels for k = 10, 20, 30, 50, 100
      Raw values: 1 = Up, 2 = Stationary, 3 = Down -> mapped cleanly to 0 = Down, 1 = Stationary, 2 = Up
      (so Z2 bid-ask reflection maps label c -> 2 - c cleanly: Down(0) <-> Up(2), Stationary(1) <-> Stationary(1)!).
"""
from __future__ import annotations

import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = (10, 20, 50, 100)
HORIZON_ROW_IDX = {10: 144, 20: 145, 30: 146, 50: 147, 100: 148}

# Exact Z2 Bid-Ask Involution on 40 raw LOB features:
# For each level l in 0..9: (4l+0=AskP, 4l+1=AskV, 4l+2=BidP, 4l+3=BidV)
# Under Z2 reflection around mid-price:
#   AskP_l -> -BidP_l  (in relative-to-mid coords: dP_ask_l <-> dP_bid_l)
#   AskV_l <-> BidV_l
Z2_SWAP_PERM = np.array(
    [x for l in range(10) for x in (4 * l + 2, 4 * l + 3, 4 * l + 0, 4 * l + 1)],
    dtype=np.int64,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_unzipped() -> dict[str, Path]:
    """Unzip Kaggle-downloaded official FI-2010 .txt.zip files if needed and return exact .txt paths."""
    specs = {
        "train_cf7": DATA_DIR / "NoAuction_Zscore_Training" / "Train_Dst_NoAuction_ZScore_CF_7.txt",
        "test_cf7": DATA_DIR / "NoAuction_Zscore_Testing" / "Test_Dst_NoAuction_ZScore_CF_7.txt",
        "test_cf8": DATA_DIR / "NoAuction_Zscore_Testing" / "Test_Dst_NoAuction_ZScore_CF_8.txt",
        "test_cf9": DATA_DIR / "NoAuction_Zscore_Testing" / "Test_Dst_NoAuction_ZScore_CF_9.txt",
    }
    for key, txt_path in specs.items():
        if not txt_path.exists():
            zp = Path(str(txt_path) + ".zip")
            # Also check top-level DATA_DIR in case kaggle placed it directly there
            if not zp.exists():
                alt = DATA_DIR / zp.name
                if alt.exists():
                    zp = alt
            if zp.exists():
                print(f"[unzip] Extracting {zp.name} -> {txt_path.parent}...", flush=True)
                with zipfile.ZipFile(zp, "r") as zf:
                    zf.extractall(txt_path.parent)
                # Handle nested folder inside zip if present
                if not txt_path.exists():
                    found = list(txt_path.parent.rglob(txt_path.name))
                    if found:
                        found[0].replace(txt_path)
            else:
                # Check if raw txt is directly in DATA_DIR
                alt_txt = DATA_DIR / txt_path.name
                if alt_txt.exists():
                    txt_path.parent.mkdir(parents=True, exist_ok=True)
                    alt_txt.replace(txt_path)
        assert txt_path.exists(), f"Missing official FI-2010 file: {txt_path}"
    return specs


def parse_fi2010_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Fast streaming parser for FI-2010 text matrix (149 rows x N cols).
    Extracts ONLY rows 0..39 (40 raw 10-level LOB features) and rows 144..148 (5 horizon labels).
    Maps raw labels {1: Up, 2: Stationary, 3: Down} -> {0: Down, 1: Stationary, 2: Up}.
    """
    t0 = time.time()
    feat_rows = []
    label_rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r_idx, line in enumerate(f):
            if r_idx < 40:
                feat_rows.append(np.fromstring(line, dtype=np.float32, sep=" "))
            elif 144 <= r_idx <= 148:
                label_rows.append(np.fromstring(line, dtype=np.float32, sep=" "))
            elif r_idx > 148:
                break
    assert len(feat_rows) == 40 and len(label_rows) == 5, f"Unexpected row layout in {path}"
    X = np.stack(feat_rows, axis=1).astype(np.float32)  # (N, 40)
    raw_y = np.stack(label_rows, axis=1).astype(np.int32)  # (N, 5) in {1, 2, 3}
    # Map 1->2 (Up), 2->1 (Stat), 3->0 (Down) via (3 - raw_y)
    uvals = set(np.unique(raw_y).tolist())
    assert uvals.issubset({1, 2, 3}), f"Unexpected label values in {path}: {uvals}"
    y = (3 - raw_y).astype(np.int8)  # 0=Down, 1=Stat, 2=Up
    print(f"[parse] {path.name}: X={X.shape}, y={y.shape}, elapsed={time.time()-t0:.1f}s", flush=True)
    return X, y


def apply_z2_lob_40(x: np.ndarray) -> np.ndarray:
    """Exact Z2 Bid-Ask Reflection on (..., 40) raw LOB Z-score features.

    For each snapshot x[..., 40]:
      - Mid-price proxy m = 0.5 * (AskP_1 + BidP_1) = 0.5 * (x[..., 0] + x[..., 2])
      - Prices reflect around 2*m? Wait: in raw price coords, reflecting the book flips
        price axis P -> -P (or P -> 2*m0 - P for window-centered prices), swapping AskP_l <-> BidP_l
        and AskV_l <-> BidV_l!
      - Because FI-2010 Z-score prices are standardized with mean ~0 across the day,
        exact price negation P -> -P swaps AskP_l <-> -BidP_l (preserving AskP_l > BidP_l:
        if AskP_l > BidP_l, then -BidP_l > -AskP_l!!), and swaps AskV_l <-> BidV_l!
    Verify: exact order-2 involution Z2(Z2(x)) == x BIT-EXACTLY!
    """
    out = x[..., Z2_SWAP_PERM].copy()
    # Negate ALL 20 price columns (indices 0, 2, 4, 6, ..., 38) so new AskP = -old BidP > new BidP = -old AskP!
    out[..., 0::2] = -out[..., 0::2]
    return out


def extract_causal_tabular_features(X_seq: np.ndarray, indices: np.ndarray, lookback: int = 100) -> tuple[np.ndarray, list[str]]:
    """Strictly causal tabular microstructure feature extractor for GBDT & LogReg baselines.

    For each target index t in `indices`, uses ONLY X_seq[t - lookback + 1 : t + 1] (zero future ticks!).
    Computes rich institutional LOB microstructure descriptors:
      - Current 40 raw LOB features at t
      - Multi-level spreads (AskP_l - BidP_l), mid-prices, level-to-level price gaps, and book slope
      - Multi-level Order Book Imbalance (OBI_1, OBI_3, OBI_5, OBI_10) & Volume-Weighted Mid-Price (VWAP/Microprice)
      - Order Flow Imbalance (OFI, Cont et al. 2014) accumulated over lags 1, 5, 10, 25, 50, 99
      - Multi-horizon mid-price returns, spread changes, OBI changes, realized volatility & tick churn
    """
    assert (indices >= lookback - 1).all(), "Index too small for lookback!"
    N = len(indices)
    cur = X_seq[indices]  # (N, 40)

    # Precompute level arrays for current snapshot t
    ask_p = cur[:, 0::4]  # (N, 10)
    ask_v = cur[:, 1::4]  # (N, 10)
    bid_p = cur[:, 2::4]  # (N, 10)
    bid_v = cur[:, 3::4]  # (N, 10)
    mid = 0.5 * (ask_p[:, 0] + bid_p[:, 0])
    spread = ask_p[:, 0] - bid_p[:, 0]

    feats = []
    names = []

    def add(a: np.ndarray, nm: str):
        feats.append(a.astype(np.float32, copy=False))
        names.append(nm)

    # 1. Current 40 raw LOB levels
    for j in range(40):
        add(cur[:, j], f"raw_{j:02d}")

    # 2. Instantaneous microstructure geometry at t
    add(mid, "mid_t")
    add(spread, "spread_l1")
    for l in range(1, 10):
        add(ask_p[:, l] - bid_p[:, l], f"spread_l{l+1}")
    for l in range(9):
        add(ask_p[:, l + 1] - ask_p[:, l], f"ask_gap_{l+1}")
        add(bid_p[:, l] - bid_p[:, l + 1], f"bid_gap_{l+1}")

    # Cumulative depth & OBI across depths 1, 2, 3, 5, 10
    eps = 1e-5
    for d in (1, 2, 3, 5, 10):
        av = ask_v[:, :d].sum(axis=1)
        bv = bid_v[:, :d].sum(axis=1)
        add(bv - av, f"vol_diff_d{d}")
        add((bv - av) / (np.abs(bv) + np.abs(av) + eps), f"obi_d{d}")
        # Volume-weighted price center vs mid
        w_ask_p = (ask_p[:, :d] * np.abs(ask_v[:, :d])).sum(axis=1) / (np.abs(ask_v[:, :d]).sum(axis=1) + eps)
        w_bid_p = (bid_p[:, :d] * np.abs(bid_v[:, :d])).sum(axis=1) / (np.abs(bid_v[:, :d]).sum(axis=1) + eps)
        add(0.5 * (w_ask_p + w_bid_p) - mid, f"vwmid_res_d{d}")

    # Level-1 microprice residual
    mp1 = (ask_p[:, 0] * np.abs(bid_v[:, 0]) + bid_p[:, 0] * np.abs(ask_v[:, 0])) / (np.abs(bid_v[:, 0]) + np.abs(ask_v[:, 0]) + eps)
    add(mp1 - mid, "microprice_res_l1")

    # 3. Strictly causal multi-lag temporal dynamics (lags 1, 2, 5, 10, 20, 50, 99 <= t!)
    lags = (1, 2, 5, 10, 20, 50, 99)
    # Precompute series-level mid, spread, OBI_1, OBI_5, vol_diff_3 across X_seq (purely pointwise at each tau <= t!)
    s_ap1 = X_seq[:, 0]
    s_av1 = X_seq[:, 1]
    s_bp1 = X_seq[:, 2]
    s_bv1 = X_seq[:, 3]
    s_mid = 0.5 * (s_ap1 + s_bp1)
    s_spr = s_ap1 - s_bp1
    s_obi1 = (s_bv1 - s_av1) / (np.abs(s_bv1) + np.abs(s_av1) + eps)
    s_av5 = X_seq[:, 1:20:4].sum(axis=1)
    s_bv5 = X_seq[:, 3:20:4].sum(axis=1)
    s_obi5 = (s_bv5 - s_av5) / (np.abs(s_bv5) + np.abs(s_av5) + eps)
    # Cont-Kukanov-Stoikov 1-tick Order Flow Imbalance (OFI_tau = dBid - dAsk at L1)
    s_ofi = np.zeros(len(X_seq), dtype=np.float32)
    d_bp = np.diff(s_bp1)
    d_ap = np.diff(s_ap1)
    e_b = np.where(d_bp > 1e-7, s_bv1[1:], np.where(d_bp < -1e-7, -s_bv1[:-1], s_bv1[1:] - s_bv1[:-1]))
    e_a = np.where(d_ap < -1e-7, s_av1[1:], np.where(d_ap > 1e-7, -s_av1[:-1], s_av1[1:] - s_av1[:-1]))
    s_ofi[1:] = e_b - e_a
    # Prefix sums strictly for causal window sums [t - L + 1 .. t]
    cs_ofi = np.concatenate([[0.0], np.cumsum(s_ofi, dtype=np.float64)])
    cs_mid = np.concatenate([[0.0], np.cumsum(s_mid, dtype=np.float64)])
    cs_mid2 = np.concatenate([[0.0], np.cumsum(s_mid.astype(np.float64) ** 2)])
    cs_obi1 = np.concatenate([[0.0], np.cumsum(s_obi1, dtype=np.float64)])
    cs_obi5 = np.concatenate([[0.0], np.cumsum(s_obi5, dtype=np.float64)])
    s_dmid_abs = np.zeros(len(X_seq), dtype=np.float32)
    s_dmid_abs[1:] = np.abs(np.diff(s_mid))
    cs_tv = np.concatenate([[0.0], np.cumsum(s_dmid_abs, dtype=np.float64)])
    s_chg = np.zeros(len(X_seq), dtype=np.float32)
    s_chg[1:] = (np.abs(np.diff(s_mid)) > 1e-7).astype(np.float32)
    cs_chg = np.concatenate([[0.0], np.cumsum(s_chg, dtype=np.float64)])

    for L in lags:
        prev_idx = indices - L
        add(s_mid[indices] - s_mid[prev_idx], f"dmid_L{L}")
        add(s_spr[indices] - s_spr[prev_idx], f"dspr_L{L}")
        add(s_obi1[indices] - s_obi1[prev_idx], f"dobi1_L{L}")
        add(s_obi5[indices] - s_obi5[prev_idx], f"dobi5_L{L}")
        add(s_ap1[indices] - s_ap1[prev_idx], f"dap1_L{L}")
        add(s_bp1[indices] - s_bp1[prev_idx], f"dbp1_L{L}")
        add(s_av1[indices] - s_av1[prev_idx], f"dav1_L{L}")
        add(s_bv1[indices] - s_bv1[prev_idx], f"dbv1_L{L}")

        # Exact causal window aggregates over [t - L + 1 .. t]
        # Note: s_ofi[t - L + 1 .. t] uses X[t - L .. t] (strictly <= t and >= t - 99!)
        ofi_sum = (cs_ofi[indices + 1] - cs_ofi[indices + 1 - L]).astype(np.float32)
        add(ofi_sum, f"ofi_sum_L{L}")
        if L >= 5:
            m_mean = (cs_mid[indices + 1] - cs_mid[indices + 1 - L]) / L
            m_var = np.maximum(0.0, (cs_mid2[indices + 1] - cs_mid2[indices + 1 - L]) / L - m_mean ** 2)
            add((s_mid[indices] - m_mean).astype(np.float32), f"mid_vs_ma_L{L}")
            add(np.sqrt(m_var).astype(np.float32), f"mid_std_L{L}")
            add(((cs_obi1[indices + 1] - cs_obi1[indices + 1 - L]) / L).astype(np.float32), f"obi1_ma_L{L}")
            add(((cs_obi5[indices + 1] - cs_obi5[indices + 1 - L]) / L).astype(np.float32), f"obi5_ma_L{L}")
            add((cs_tv[indices + 1] - cs_tv[indices + 1 - L]).astype(np.float32), f"mid_tv_L{L}")
            add((cs_chg[indices + 1] - cs_chg[indices + 1 - L]).astype(np.float32), f"mid_chg_cnt_L{L}")

    X_feat = np.column_stack(feats).astype(np.float32, copy=False)
    return X_feat, names


def build_cache_and_manifest():
    specs = ensure_unzipped()
    manifest = {"dataset": "FI-2010 Nasdaq Nordic Limit Order Book (NoAuction_Zscore, CF_7..CF_9)", "files": {}}
    for key, p in specs.items():
        manifest["files"][key] = {
            "path": str(p.relative_to(ROOT)),
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }

    X_tr, y_tr = parse_fi2010_txt(specs["train_cf7"])
    X_te8, y_te8 = parse_fi2010_txt(specs["test_cf7"])
    X_te9, y_te9 = parse_fi2010_txt(specs["test_cf8"])
    X_te10, y_te10 = parse_fi2010_txt(specs["test_cf9"])

    # Verify exact Z2 involution on real FI-2010 data!
    z1 = apply_z2_lob_40(X_tr[:10000])
    z2 = apply_z2_lob_40(z1)
    max_z2_err = float(np.max(np.abs(X_tr[:10000] - z2)))
    assert max_z2_err == 0.0, f"Z2 not exact order-2 involution: {max_z2_err}"

    # Verify exact AskPrice > BidPrice preservation under Z2!
    orig_spr = X_tr[:10000, 0] - X_tr[:10000, 2]
    z1_spr = z1[:, 0] - z1[:, 2]
    spr_err = float(np.max(np.abs(orig_spr - z1_spr)))
    print(f"[verify] Z2^2 exact err={max_z2_err:.1e} | spread invariance err={spr_err:.2e}", flush=True)
    assert spr_err < 1e-6

    manifest["counts"] = {
        "train_days_1_7": int(len(X_tr)),
        "test_day_8": int(len(X_te8)),
        "test_day_9": int(len(X_te9)),
        "test_day_10": int(len(X_te10)),
        "test_total": int(len(X_te8) + len(X_te9) + len(X_te10)),
        "total_noauction_snapshots": int(len(X_tr) + len(X_te8) + len(X_te9) + len(X_te10)),
    }
    for hi, h in enumerate((10, 20, 30, 50, 100)):
        c_tr = np.bincount(y_tr[:, hi], minlength=3).tolist()
        y_te_all = np.concatenate([y_te8[:, hi], y_te9[:, hi], y_te10[:, hi]])
        c_te = np.bincount(y_te_all, minlength=3).tolist()
        manifest[f"class_balance_k{h}"] = {"train_down_stat_up": c_tr, "test_down_stat_up": c_te}

    (DATA_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    np.savez(
        CACHE_DIR / "fi2010_parsed.npz",
        X_tr=X_tr, y_tr=y_tr,
        X_te8=X_te8, y_te8=y_te8,
        X_te9=X_te9, y_te9=y_te9,
        X_te10=X_te10, y_te10=y_te10,
    )
    print(f"[DONE] Cached fi2010_parsed.npz & manifest_sha256.json | total={manifest['counts']['total_noauction_snapshots']:,d} snapshots!", flush=True)


if __name__ == "__main__":
    build_cache_and_manifest()
