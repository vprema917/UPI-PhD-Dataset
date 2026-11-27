# Objective 2: Payment reliability, fraud and dispute risk of UPI member banks (Isolation Forest, k-means)

Study period: April 2016 – March 2026 (each dataset starts when NPCI began publishing it).

## Input data (`data/`)

| File | Description | Period | Source | Rows |
|---|---|---|---|---|
| npci_ecosystem_monthly_2020_2026.csv | P2P / P2M split and remitter / beneficiary approval, business decline and technical decline | Jan 2020 – Mar 2026 | NPCI – UPI Ecosystem Statistics | 75 |
| npci_remitter_banks_FY2025-26.csv | Performance of 54 remitter banks (12-month averages) | FY2025-26 | NPCI – UPI Member Bank Performance | 54 |
| npci_remitter_top8_panel_2020_2026.csv | Monthly volume, business and technical decline of the 8 largest remitter banks | Jan 2020 – Mar 2026 | NPCI – Top Remitter Banks | 592 |
| npci_chargebacks_monthly_2021_2026.csv | UPI chargebacks (disputes): received, contested, accepted | Mar 2021 – Mar 2026 | NPCI – UPI Chargeback Statistics | 61 |
| loksabha_upi_frauds_FY2022_2026.csv | UPI fraud cases and amount | FY2021-22 – FY2025-26 (Apr–Nov) | Lok Sabha USQ 2481, Ministry of Finance, 15 Dec 2025 | 5 |
| npci_upi_monthly_2016_2026.csv | UPI monthly volume, value and banks live | Apr 2016 – Mar 2026 | NPCI – UPI Product Statistics | 120 |

## Results (`results/`)

Tables produced by `code/obj2_reliability_risk.py`.

- obj2_anomalies_by_year.csv (7 rows)
- obj2_bank_clusters.csv (3 rows)
- obj2_banks_with_cluster.csv (54 rows)
- obj2_chargebacks_by_fy.csv (6 rows)
- obj2_fraud_intensity_loksabha.csv (5 rows)
- obj2_isolation_forest_anomalies.csv (18 rows)
- obj2_kruskal_wallis.csv (2 rows)
- obj2_reliability_by_bank_type.csv (5 rows)
- obj2_reliability_by_fy.csv (7 rows)
- obj2_silhouette.csv (5 rows)
- obj2_td_change_test.csv (1 rows)

## Reproduce

Place the CSV files in a `data/` folder next to `code/` and run `python code/obj2_reliability_risk.py` (requires pandas, numpy, scikit-learn, statsmodels, matplotlib).
