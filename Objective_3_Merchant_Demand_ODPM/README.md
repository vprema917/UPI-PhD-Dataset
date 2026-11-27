# Objective 3: P2M demand, its drivers and the Optimised Dynamic Pricing Model (ODPM)

Study period: April 2016 – March 2026 (each dataset starts when NPCI began publishing it).

## Input data (`data/`)

| File | Description | Period | Source | Rows |
|---|---|---|---|---|
| npci_ecosystem_monthly_2020_2026.csv | P2P / P2M split and remitter / beneficiary approval, business decline and technical decline | Jan 2020 – Mar 2026 | NPCI – UPI Ecosystem Statistics | 75 |
| npci_mcc_top20_monthly_2022_2026.csv | Volume and value of the top 20 Merchant Category Codes | Apr 2022 – Mar 2026 | NPCI – Merchant Category Classification | 805 |
| npci_chargebacks_monthly_2021_2026.csv | UPI chargebacks (disputes): received, contested, accepted | Mar 2021 – Mar 2026 | NPCI – UPI Chargeback Statistics | 61 |

## Results (`results/`)

Tables produced by `code/obj3_p2m_pricing.py`.

- obj3_merchant_categories.csv (15 rows)
- obj3_odpm_index_monthly.csv (61 rows)
- obj3_ols_p2m_growth_on_reliability.csv (4 rows)
- obj3_p2m_share_march_each_year.csv (6 rows)
- obj3_rf_driver_importance.csv (9 rows)
- obj3_rf_performance.csv (5 rows)

## Reproduce

Place the CSV files in a `data/` folder next to `code/` and run `python code/obj3_p2m_pricing.py` (requires pandas, numpy, scikit-learn, statsmodels, matplotlib).
