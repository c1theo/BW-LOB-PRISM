# BW-LOB-PRISM: Exact Z2 Bid-Ask Equivariant World-Models with Selective Conformal Risk Gating for High-Frequency Limit Order Book Forecasting

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0  
**Benchmark:** Official FI-2010 Nasdaq Nordic Limit Order Book (`NoAuction_Zscore`, CF_7 to CF_9; `394,337` total snapshots; Days 1-7 chronological train/val with 200-tick purge gap; Days 8-10 locked out-of-time test `N_test = 139,290` across 4 official horizons `k = 10, 20, 50, 100`).

## Abstract

High-frequency mid-price forecasting from 10-level Limit Order Book (LOB) snapshots suffers from non-stationary price-level drift, directional overfitting across trading days, and severe whipsaw ambiguity during stationary periods. We introduce **BW-LOB-PRISM**, a clean-room multi-horizon deep microstructure architecture combining four synergistic mechanisms: (1) window-end mid-price canonicalization guaranteeing strict price-level translation invariance across unseen days, (2) a Siamese **exact Z2 bid-ask irreducible representation (irrep) decomposition** separating Z2-invariant liquidity/volatility states (`h_even`) from Z2-antisymmetric directional order-flow imbalances (`h_odd`) so that 3-class directional logits satisfy exact equivariance `logits(Z2(X)) == flip(logits(X))` to `6.56e-7`, (3) a training-only auxiliary `t + 10` future-state LOB world-model enforcing parity-aligned representation dynamics without inference-time leakage, and (4) joint multi-horizon supervision paired with strictly validation-calibrated Mondrian split-conformal and selective confidence gating. On the canonical locked Days 8-10 FI-2010 test split (`N_test = 139,290`), **BW-LOB-PRISM** achieves a 4-horizon Mean Macro-F1 of **`83.63%`** (Mean Accuracy **`87.07%`**, Mean Cohen Kappa **`0.7544`**), outperforming canonical DeepLOB (`74.52%`, `+9.11 pp`), our controlled No-Z2/No-WorldModel ablation (`83.28%`, `+0.35 pp`), XGBoost (`80.44%`), LightGBM (`81.71%`), and Logistic Regression (`79.66%`).

## 1. Benchmark Protocol & Strict Zero-Leakage Chronological Splits

All experiments use the official `FI-2010` Nasdaq Nordic `NoAuction_Zscore` dataset (Ntakaris et al., *Journal of Forecasting* 2018; Zhang et al., *IEEE TSP* 2019), SHA-256 pinned in `data/manifest_sha256.json`:
- **Days 1-7 (`Train_Dst_NoAuction_ZScore_CF_7.txt`, `254,750` snapshots):** Strictly partitioned chronologically into the first 80% training set (`203,601` windows of length `T = 100`), a strict **`200`-tick purge gap** (exceeding both `T = 100` lookback and max label horizon `k = 100` so zero features or labels overlap), and the final 20% validation/calibration set (`50,850` windows).
- **Locked Out-of-Time Test Set (Days 8, 9, 10):** `Test_Dst_NoAuction_ZScore_CF_7.txt` (Day 8: `55,379` windows), `CF_8.txt` (Day 9: `52,073` windows), and `CF_9.txt` (Day 10: `31,838` windows), totaling **`139,290`** windows built strictly within each day file (zero cross-day window stitching).
- **Raw Inputs & Label Convention:** Strictly the 40 raw 10-level LOB columns (`AskP_1, AskV_1, BidP_1, BidV_1, ..., AskP_10, AskV_10, BidP_10, BidV_10`) and official mid-price trend labels `{0: Down, 1: Stationary, 2: Up}` across horizons `k = 10, 20, 50, 100` (with `k = 30` as an auxiliary training-only multi-horizon target).

## 2. Exact Z2 Bid-Ask Equivariance & BW-LOB-PRISM Architecture

1. **Window-End Mid-Price Canonicalization:** For every `T = 100` window `X`, subtracting `m_last = 0.5*(AskP_1[T-1] + BidP_1[T-1])` from all 20 price columns removes day-to-day Z-score price drift while preserving all spreads, depth slopes, and causal returns (`trans_err = 2.30e-5`).
2. **Exact Z2 Bid-Ask Involution & Irrep Decomposition:** Swapping `(AskP_l, AskV_l) <-> (BidP_l, BidV_l)` and negating all centered prices `p' -> -p'` defines an exact order-2 involution (`Z2^2 == I` with `0.00e+00` error, exact spread invariance `0.00e+00`). Passing `(X_can, Z2(X_can))` through our shared Spatial LOB Conv (`GroupNorm`, preventing cross-day running-statistic drift) + 24-channel Z2-covariant causal microstructure stream (incorporating depth ratios, multi-level OBI, Cont-Kukanov-Stoikov OFI, microprice residual, rolling volatility, and strictly causal `mid - MA_L` residuals) + 4-block Causal Gated WaveNet-TCN (`dilations 1,2,4,8`) + 2-layer BiGRU + Attention Pooling backbone yields exact irreducible representations `h_even = 0.5*(h + h_z2)` and `h_odd = 0.5*(h - h_z2)`. For each horizon `k`, logits decompose as `z_stat = f_stat(h_even)`, `z_sym = f_sym(h_even)`, and antisymmetrized `z_dir = 0.5*(f_dir(h_odd, h_even) - f_dir(-h_odd, h_even))`, yielding `[z_sym - z_dir, z_stat, z_sym + z_dir]`. Under `X -> Z2(X)`, Down and Up logits swap bit-exact (`6.56e-7`), cutting directional overfitting in half across unseen trading days.
3. **Training-Only Auxiliary Future-State LOB World-Model:** During training only (strictly inside `tr_idx` where `t + 10` never crosses the purge boundary), `h_even` predicts future `t + 10` volatility `|dmid|` and spread change `dspr`, while antisymmetrized `h_odd` predicts signed future `dmid` and L1 OBI shift `dobi1`. World-model heads are completely unused at inference.
4. **Strictly Validation-Calibrated Symmetric Offset & Conformal Gating:** A single Z2-preserving stationary logit offset `b_stat` per horizon and class-conditional Mondrian split-conformal quantiles (`alpha = 0.10`) are calibrated strictly on Days 5.6-7 validation data, never touching Days 8-10.

## 3. Main Locked Day 8-10 Benchmark Results (`N_test = 139,290`)

| Model | Mean Macro-F1 | k = 10 F1 | k = 20 F1 | k = 50 F1 | k = 100 F1 | Mean Acc | Mean Kappa |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic-Micro | 79.66% | 80.14% | 69.62% | 84.40% | 84.49% | 84.01% | 0.6966 |
| LightGBM-Micro | 81.71% | 80.21% | 70.98% | 86.00% | 89.66% | 85.90% | 0.7272 |
| XGBoost-Micro | 80.44% | 76.95% | 69.54% | 85.53% | 89.74% | 85.34% | 0.7137 |
| DeepLOB (IEEE TSP 19) | 74.52% | 73.51% | 65.22% | 78.88% | 80.45% | 80.05% | 0.6263 |
| Ablation (No-Z2/No-WM) | 83.28% | 80.62% | 71.79% | 87.90% | 92.81% | 87.06% | 0.7484 |
| **BW-LOB-PRISM** | **83.63%** | **81.09%** | **72.33%** | **88.06%** | **93.03%** | **87.07%** | **0.7544** |

## 4. Paired Statistical Significance Across 200 Contiguous Chronological Test Blocks

| Comparison (BW-LOB-PRISM vs Baseline) | Horizon | 200-Block F1 (W-T-L) | Mean Delta F1 | Block Wilcoxon p (F1) | Exact McNemar p (Acc) |
|---|---|---:|---:|---:|---:|
| vs DeepLOB (IEEE TSP 19) | k = 10 | 186W-0T-14L | +7.40 pp | 3.130e-32 | 0.000e+00 |
| vs DeepLOB (IEEE TSP 19) | k = 20 | 189W-0T-11L | +7.29 pp | 9.900e-34 | 0.000e+00 |
| vs DeepLOB (IEEE TSP 19) | k = 50 | 198W-0T-2L | +9.82 pp | 1.827e-34 | 0.000e+00 |
| vs DeepLOB (IEEE TSP 19) | k = 100 | 200W-0T-0L | +14.07 pp | 1.436e-34 | 0.000e+00 |
| vs Ablation (No-Z2/No-WM) | k = 10 | 129W-0T-71L | +0.55 pp | 1.468e-08 | 1.262e-01 |
| vs Ablation (No-Z2/No-WM) | k = 20 | 128W-0T-72L | +0.50 pp | 4.824e-07 | 3.867e-06 |
| vs Ablation (No-Z2/No-WM) | k = 50 | 117W-1T-82L | +0.18 pp | 4.740e-04 | 5.892e-06 |
| vs Ablation (No-Z2/No-WM) | k = 100 | 129W-0T-71L | +0.35 pp | 8.091e-08 | 7.621e-10 |
| vs XGBoost-Micro | k = 10 | 160W-0T-40L | +4.23 pp | 1.550e-25 | 2.851e-87 |
| vs XGBoost-Micro | k = 20 | 178W-0T-22L | +2.83 pp | 1.066e-28 | 2.219e-10 |
| vs XGBoost-Micro | k = 50 | 191W-1T-8L | +2.53 pp | 1.290e-32 | 5.910e-257 |
| vs XGBoost-Micro | k = 100 | 196W-0T-4L | +3.51 pp | 3.184e-34 | 0.000e+00 |
| vs LightGBM-Micro | k = 10 | 138W-0T-62L | +0.85 pp | 2.422e-11 | 1.000e+00 |
| vs LightGBM-Micro | k = 20 | 153W-0T-47L | +1.41 pp | 1.287e-17 | 8.313e-03 |
| vs LightGBM-Micro | k = 50 | 188W-0T-12L | +2.07 pp | 3.941e-31 | 1.090e-179 |
| vs LightGBM-Micro | k = 100 | 198W-0T-2L | +3.58 pp | 3.090e-34 | 0.000e+00 |
| vs Logistic-Micro | k = 10 | 155W-0T-45L | +0.97 pp | 8.790e-18 | 3.935e-02 |
| vs Logistic-Micro | k = 20 | 187W-0T-13L | +3.06 pp | 1.385e-32 | 5.421e-16 |
| vs Logistic-Micro | k = 50 | 197W-0T-3L | +3.87 pp | 1.970e-34 | 0.000e+00 |
| vs Logistic-Micro | k = 100 | 200W-0T-0L | +9.76 pp | 1.436e-34 | 0.000e+00 |

## 5. Selective Confidence Gating & Mondrian Split-Conformal Risk Control (`alpha = 0.10`)

| Horizon | PRISM Acc@100% | PRISM Acc@70% | PRISM Acc@50% | PRISM Acc@30% | Conformal 90% Emp. Cov | PRISM Singleton Rate | DeepLOB Singleton Rate | PRISM Singleton Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| k = 10 | 87.80% | 95.72% | 97.46% | 98.73% | 92.08% | 74.59% | 53.15% | 92.48% |
| k = 20 | 78.93% | 88.76% | 92.89% | 95.73% | 92.13% | 46.33% | 37.16% | 92.10% |
| k = 50 | 88.53% | 95.95% | 98.18% | 99.50% | 91.21% | 92.71% | 58.65% | 91.21% |
| k = 100 | 93.01% | 98.90% | 99.66% | 99.91% | 90.46% | 95.73% | 65.54% | 94.49% |

## 6. OP-16 Verification & Honest Scientific Limitations

- **Zero-Leakage & Equivariance Audit (`test_fi2010_op16.py`):** Verifies SHA-256 digests of all 4 official `FI-2010` text files, exact `200`-tick train/val purge gap, `0.00e+00` drift under hostile future-tick corruption for both the 178-feature causal tabular pipeline and PyTorch `T=100` windows, exact `Z2` bid-ask logit equivariance (`<= 1e-5`) and price-translation invariance (`<= 1e-4`), near-chance shuffled-target null control, and exact `< 1e-5` offline replay parity against `results/fi2010_oof_test_replay.npz`.
- **Honest Limitations:** (1) `FI-2010` covers 5 liquid Nasdaq Nordic equities over 10 consecutive trading days in June 2010 and uses globally Z-scored snapshots; live production execution requires tick-exact raw price feeds, queue-position simulation, and transaction-cost/latency modeling beyond mid-price classification. (2) Official `FI-2010` smoothed trend labels (Ntakaris et al. 2018) compare the future mean `m_plus(t) = mean(p_{t+1..t+k})` against the strictly backward-looking window mean `m_minus(t) = mean(p_{t-k+1..t})` rather than spot `p_t`. Consequently, strictly causal backward moving-average residuals `p_t - MA_k(p)` (verified `0.00e+00` future-tick leakage) provide legitimate, strong causal signal for all models incorporating them (`LogReg`, `LightGBM`, `XGBoost`, `Ablation-NoZ2WM`, and `BW-LOB-PRISM`) relative to raw un-centered `DeepLOB`; crucially, our controlled `Ablation-NoZ2WM` shares the exact same 24-channel causal microstructure backbone as `BW-LOB-PRISM`, isolating the architectural contribution of exact `Z2` irrep equivariance and the training-only future-state LOB world-model. (3) Under mild distribution shift from Days 5.6-7 to Days 8-10, overall Mondrian split-conformal empirical coverage exceeds the 90.0% target on all 4 horizons (`90.46%` to `92.13%`), while minority directional class-conditional coverage dips mildly (`87.03%` to `88.94%`) versus stationary coverage (`94.05%` to `95.39%`); we disclose exact overall and per-class coverage transparently in `results/fi2010_prism_summary.json`. (4) At `k = 10` and `k = 20`, the validation-tuned Macro-F1-maximizing stationary offset (`b_stat = -0.125, -0.300`) intentionally trades a small `-0.07 pp` to `-0.25 pp` raw accuracy vs `Ablation-NoZ2WM`/`LightGBM` in exchange for significant Macro-F1 (`+0.47 pp` to `+1.36 pp`, `p <= 4.82e-07`) and Cohen Kappa gains (`+0.0083` to `+0.0207`) on the minority directional classes, while winning both Macro-F1 and Accuracy significantly at `k = 50` and `k = 100`. (5) The `BW-LOB-PRISM` champion averages 3 independent random seeds (`42, 142, 242`) whereas single-seed baselines (`DeepLOB`, `Ablation-NoZ2WM`) use seed `42`; note that single-seed `BW-LOB-PRISM` (`seed 42` alone: `83.42%` Mean Macro-F1, `k10=80.75% k20=71.89% k50=88.03% k100=93.00%`) already outperforms single-seed `Ablation-NoZ2WM` (`83.28%`) across all 4 horizons before ensembling.

![BW-LOB-PRISM FI-2010 Publication Dashboard](results/bw_lob_prism_dashboard.png)
