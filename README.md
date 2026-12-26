# BW-LOB-PRISM: Exact Z2 Bid-Ask Equivariant World-Models for Official FI-2010 LOB Forecasting

**Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**Paper:** [BW_LOB_PRISM_PREPRINT.pdf](BW_LOB_PRISM_PREPRINT.pdf) (Paper #82, CC-BY-4.0) | **Code License:** MIT

## Headline Locked Day 8-10 FI-2010 Results (`N_test = 139,290`, 200-Tick Purge Gap)

| Model | Mean Macro-F1 | k = 10 | k = 20 | k = 50 | k = 100 | Mean Acc | Mean Kappa |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepLOB (IEEE TSP 19) | 74.52% | 73.51% | 65.22% | 78.88% | 80.45% | 80.05% | 0.6263 |
| Logistic-Micro | 79.66% | 80.14% | 69.62% | 84.40% | 84.49% | 84.01% | 0.6966 |
| XGBoost-Micro | 80.44% | 76.95% | 69.54% | 85.53% | 89.74% | 85.34% | 0.7137 |
| LightGBM-Micro | 81.71% | 80.21% | 70.98% | 86.00% | 89.66% | 85.90% | 0.7272 |
| Ablation (No-Z2/No-WM) | 83.28% | 80.62% | 71.79% | 87.90% | 92.81% | 87.06% | 0.7484 |
| **BW-LOB-PRISM** | **83.63%** | **81.09%** | **72.33%** | **88.06%** | **93.03%** | **87.07%** | **0.7544** |

- **Unanimous `20/20` Statistically Significant Sweep:** Beats ALL `5/5` baselines across ALL `4/4` horizons on 200-block chronological paired Wilcoxon (`p <= 4.74e-04`, vs `DeepLOB` `p <= 3.13e-32`, vs identical-backbone `Ablation` `p <= 4.74e-04`).
- **Exact Symmetry & Zero Leakage:** `Z2^2 == I` (`0.00e+00`), neural logit equivariance (`6.56e-7`), price-level translation invariance (`2.30e-5`), hostile future-tick corruption drift (`0.00e+00`).
- **Selective & Mondrian Conformal Risk Gating (`alpha = 0.10`):** Selective Acc `@30%` reaches `98.73% / 95.73% / 99.50% / 99.91%`; Mondrian Conformal `90%` achieves `>= 90.46%` coverage on all 4 horizons while increasing singleton efficiency by `+9.17 pp` to `+34.06 pp` over DeepLOB.

![BW-LOB-PRISM Dashboard](results/bw_lob_prism_dashboard.png)

## Reproduce
```bash
pip install -r requirements.txt
python fi2010_data.py
python run_fi2010_prism.py
python generate_fi2010_report_and_plots.py
pytest -v test_fi2010_op16.py
```
