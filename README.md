# Cross-Asset Credit Spillovers: Oracle Corporate Bond Modeling (Python)

Empirical time-series and machine-learning study testing whether daily equity returns, Treasury yield shifts, and volatility shocks predict next-day corporate bond returns for an investment-grade issuer (**Oracle Corporation, ORCL**).

> **Context:** Developed as the Python exploratory companion for **SMU MSc in Quantitative Finance (QF603 — Quantitative Analysis of Financial Markets)**. While the final group presentation focused on Oracle's rolling on-the-run 10-year **Option-Adjusted Spread (OAS)** (`2017–2026`, 2,344 trading days) with Student-$t$ GARCH(1,1) volatility calibration in R, this repository packages the Python pipeline covering a **9-tranche amount-weighted Oracle bond composite** (`2015–2026`, 2,874 trading days) across **ARIMAX**, **VAR (Granger Causality)**, and **LightGBM**.

---

## Key Research Questions
1. **Does equity lead corporate credit?** Using Merton's (1974) structural intuition and Fieberg et al.'s cross-asset spillover framing, do lagged ORCL equity returns carry statistically significant predictive power for next-day bond returns?
2. **Does linear econometric forecasting beat a random walk out-of-sample?** Evaluated strictly via a chronological `70% Train / 10% Validation / 20% Out-of-Sample Test` split against a zero-return benchmark.
3. **Do non-linear tree models or residual diagnostics reveal regime structure?** Comparing regularized LightGBM against linear ARIMAX/VAR and testing innovations for volatility clustering (Engle ARCH-LM & Ljung-Box on squared residuals).

---

## Repository Structure
```text
oracle-credit-spillover-arimax/
├── oracle_credit_spillover_arimax.ipynb   # Cleaned end-to-end modeling & diagnostics notebook
├── requirements.txt                        # Python dependencies
├── README.md                               # Project documentation & results summary
├── .gitignore                              # Excludes proprietary *.xlsb data & caches
├── data/                                   # Place raw Bloomberg export here (gitignored)
│   └── Oracle_shared.xlsb                  # (Not committed due to Bloomberg licensing)
└── outputs/                                # Generated CSV tables & diagnostic chart
    ├── oos_model_comparison.csv
    └── oracle_credit_spillover_diagnostics.png
```

---

## Methodology & Engineering Highlights

### 1. Multi-Tranche Bond Panel & Feature Engineering
- Dynamically parses multi-tranche Bloomberg `.xlsb` exports (**9 Oracle bond tranches**, `2015-04-30` to `2026-10-08`, `2,957` raw rows), converting Excel serial dates (`origin="1899-12-30"`), deduplicating timestamps, and building an **amount-issued weighted ex-coupon price log-return composite**.
- Merges bond returns with **ORCL equity** (`Adj Close` log returns), **CBOE VIX** (`^VIX` log changes) via `yfinance`, and **US 10Y Treasury yields** (`DGS10` daily decimal changes, `ffill(limit=2)` for holiday gaps) via FRED — yielding **2,874 active trading days** (`2015-05-06` to `2026-10-08`).
- Confirms stationarity ($I(0)$) across all transformed series strictly on the in-sample window (`2,299` obs) via dual **ADF** and **KPSS** tests.

### 2. Chronological Splits & Anti-Leakage Controls
- **LightGBM Train (`70%`):** `2015-05-06` → `2023-05-01` (`2,011` obs)
- **LightGBM Validation / Early Stopping (`10%`):** `2023-05-02` → `2024-06-24` (`288` obs)
- **ARIMAX / VAR In-Sample (`80%`):** `2015-05-06` → `2024-06-24` (`2,299` obs)
- **Holdout Out-of-Sample Test (`20%`):** `2024-06-25` → `2026-10-08` (`575` obs)

| Model | Specification | Leakage / Alignment Safeguards |
| :--- | :--- | :--- |
| **Naive Benchmark** | $\hat{r}_t = 0$ (random walk in log prices) | Zero parameters; reference baseline for Campbell-Thompson OOS $R^2$ |
| **ARIMAX** | `SARIMAX(p, 0, q)` selected by in-sample AICc with lagged exogenous inputs (`t-1`, `t-2`) | Dependent lag excluded from `exog` to prevent AR/exog collinearity; frozen params applied via Kalman filter |
| **VAR** | Joint `[r_orcl_bond, r_eq_orcl, d_treas_10y]`, lag order selected by BIC | Bidirectional Granger causality $F$-tests; strictly 1-step-ahead aligned forecasts |
| **LightGBM** | Regularized shallow trees (`max_depth=3`, `num_leaves=12`, `min_child_samples=30`, L1/L2 = `0.2`) | Early stopping strictly on chronological 10% validation fold — holdout test set untouched |

---

## Empirical Findings

### In-Sample Diagnostics (`2015-05-06` to `2024-06-24`, `n = 2,299`)
- **Dual Stationarity (ADF & KPSS):** All four transformed series reject a unit root (`ADF`: `-16.093` to `-36.130`, all $p \le 5.23 \times 10^{-29}$) and fail to reject level-stationarity (`KPSS`: `0.020` to `0.235`, all $p \ge 0.10$, 5% CV = `0.463`).
- **`ARIMAX(2, 0, 0)` Selected by AICc (`-19,454.97`; `ARIMAX(1, 0, 0)` lowest BIC `-19,414.79`):**
  - `lag1_r_eq_orcl`: $+0.0193$ ($SE = 0.003, z = 6.045, p < 0.001$)
  - `lag2_r_eq_orcl`: $-0.0060$ ($SE = 0.003, z = -2.238, p = 0.025$)
  - `lag1_d_treas_10y`: $+0.3359$ ($SE = 0.123, z = 2.736, p = 0.006$) — modest 1-day partial reversal / close-timing asynchronicity
  - `lag1_d_ln_vix`: $-0.0018$ ($SE = 0.001, z = -2.107, p = 0.035$)
  - `ar.L1`: $+0.0693$ ($p < 0.001$), `ar.L2`: $+0.0299$ ($p = 0.036$)
- **Asymmetric Bidirectional `VAR(1)` Granger Causality:**
  - `Equity -> Bond`: $F = 23.79, p = 1.10 \times 10^{-6}$
  - `Bond -> Equity`: $F = 8.49, p = 3.59 \times 10^{-3}$ *(~1/3 the $F$-stat; reflects shared macro/duration shocks before stripping out rates via OAS)*
- **Residual Diagnostics (`ARIMAX(2, 0, 0)`):**
  - Ljung-Box on residuals (lag 10): `stat = 15.87` *(unadjusted $df = 10, p = 0.103$; Box-Jenkins adjusted $df = 8, p = 0.044$)*
  - Ljung-Box on squared residuals (lag 10): `stat = 1,075.41` ($p = 1.05 \times 10^{-224}$)
  - Engle ARCH-LM (lag 5): `stat = 377.03` ($p = 2.64 \times 10^{-79}$) — strongly motivates pairing the mean equation with **Student-$t$ GARCH(1,1)** volatility modeling (implemented in the companion rolling 10Y OAS study).
- **LightGBM Early Stopping:** Converged at iteration **`141`** (selected strictly on the 288-day validation fold).

### Out-of-Sample Evaluation (`2024-06-25` to `2026-10-08`, `n = 575`)

| Model | RMSE (bp) | RMSE vs Naive (%) | MAE (bp) | OOS $R^2$ (vs 0) | Hit Rate (%) | Sign $p$ | Top-20% Hit (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive (Zero Return)** | 23.73 | 0.00% | 17.99 | 0.00000 | — | — | — |
| **ARIMAX(2, 0, 0)** | 24.29 | +2.32% | 18.63 | -0.04700 | 50.61% | 0.4012 | **56.52%** |
| **VAR(1)** | 24.12 | +1.63% | 18.67 | -0.03295 | 51.13% | 0.3084 | 53.04% |
| **LightGBM** | **23.69** | **-0.20%** | 18.05 | **+0.00404** | 51.13% | 0.3084 | 54.03% |

*(Note: In the rebuilt notebook, `evaluate_predictions` also prints exact `Top-20% n` and one-sided `Top-20% p` values — for `ARIMAX(2, 0, 0)`, `65/115` days = `56.52%`, one-sided $p \approx 0.096$, borderline at the 10% level.)*

![Oracle Credit Spillover Diagnostics](outputs/oracle_credit_spillover_diagnostics.png)

- **Key Economic Takeaway:** Daily point forecasts cluster tightly around the zero-return baseline (~24 bps/day), reflecting fast price discovery in liquid investment-grade credit. `LightGBM` marginally outperforms linear `ARIMAX(2, 0, 0)` out of sample (`-0.20%` RMSE) by capping tail extrapolation on extreme single-day equity gap days, and tree split gain concentrates strictly on 1-day lagged predictors (`lag1_r_eq_orcl` > `lag1_d_treas_10y` > `lag1_d_ln_vix`), with zero gain on 2-day equity lags or lagged bond returns.

---

## Quickstart

### Option A — Google Colab
1. Upload `oracle_credit_spillover_arimax.ipynb` to Colab.
2. In Colab's **Files** panel, upload `Oracle_shared.xlsb` (either in the root directory or inside a `data/` subfolder — the notebook checks both paths automatically).
3. Uncomment `!pip install -q pyxlsb` in Cell 1 if needed, then run **Runtime → Run all**.

### Option B — Local Jupyter
```bash
# 1. Clone repository and install dependencies
git clone https://github.com/ruihon5/oracle-credit-spillover-arimax.git
cd oracle-credit-spillover-arimax
pip install -r requirements.txt

# 2. Place your Bloomberg Oracle multi-tranche export at:
#    data/Oracle_shared.xlsb

# 3. Launch Jupyter and run all cells
jupyter notebook oracle_credit_spillover_arimax.ipynb
```

> **Data Licensing Note:** `Oracle_shared.xlsb` contains proprietary Bloomberg bond pricing data and is excluded from version control via `.gitignore` (`data/*.xlsb`, `*.xlsb`).

---

## License
Released under the MIT License (code and documentation only; raw vendor data excluded).
