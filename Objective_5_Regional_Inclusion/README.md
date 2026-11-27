# Objective 5: Regional inclusion, fraud exposure, hypothesis tests and policy

Study period: April 2016 – March 2026 (each dataset starts when NPCI began publishing it).

## Input data (`data/`)

| File | Description | Period | Source | Rows |
|---|---|---|---|---|
| npci_statewise_monthly_2023_2026.csv | State-wise UPI volume | Jul 2023 – Mar 2026 | NPCI – UPI Statewise Statistics | 1221 |
| npci_upi_apps_quarterly_2020_2026.csv | UPI application volumes (quarter-end months) | Dec 2020 – Mar 2026 | NPCI – UPI Ecosystem Statistics (Apps) | 22 |
| loksabha_upi_frauds_FY2022_2026.csv | UPI fraud cases and amount | FY2021-22 – FY2025-26 (Apr–Nov) | Lok Sabha USQ 2481, Ministry of Finance, 15 Dec 2025 | 5 |
| npci_upi_monthly_2016_2026.csv | UPI monthly volume, value and banks live | Apr 2016 – Mar 2026 | NPCI – UPI Product Statistics | 120 |

## Results (`results/`)

Tables produced by `code/obj5_inclusion_impact.py`.

- obj5_app_concentration.csv (22 rows)
- obj5_concentration_trend_test.csv (2 rows)
- obj5_fraud_exposure_by_fy.csv (5 rows)
- obj5_hypothesis_tests.csv (5 rows)
- obj5_policy_recommendations.csv (7 rows)
- obj5_state_concentration_monthly.csv (33 rows)
- obj5_state_growth.csv (36 rows)

## Reproduce

Place the CSV files in a `data/` folder next to `code/` and run `python code/obj5_inclusion_impact.py` (requires pandas, numpy, scikit-learn, statsmodels, matplotlib).
