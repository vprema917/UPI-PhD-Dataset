# Objective 4: Blockchain smart-contract framework as a layer on top of UPI

Study period: April 2016 – March 2026 (each dataset starts when NPCI began publishing it).

## Input data (`data/`)

| File | Description | Period | Source | Rows |
|---|---|---|---|---|
| npci_chargebacks_monthly_2021_2026.csv | UPI chargebacks (disputes): received, contested, accepted | Mar 2021 – Mar 2026 | NPCI – UPI Chargeback Statistics | 61 |
| npci_chargebacks_by_bank_FY2025-26.csv | Chargebacks received and accepted by bank | FY2025-26 | NPCI – UPI Chargeback Statistics (bank-wise) | 26 |
| loksabha_upi_frauds_FY2022_2026.csv | UPI fraud cases and amount | FY2021-22 – FY2025-26 (Apr–Nov) | Lok Sabha USQ 2481, Ministry of Finance, 15 Dec 2025 | 5 |

## Results (`results/`)

Tables produced by `code/obj4_blockchain_framework.py`.

- obj4_block_headers.csv (13 rows)
- obj4_contested_share_test.csv (1 rows)
- obj4_dispute_fraud_problem_size.csv (7 rows)
- obj4_dispute_rate_test.csv (1 rows)
- obj4_ledger_integrity_test.csv (10 rows)
- obj4_smart_contract_design.csv (5 rows)

## Reproduce

Place the CSV files in a `data/` folder next to `code/` and run `python code/obj4_blockchain_framework.py` (requires pandas, numpy, scikit-learn, statsmodels, matplotlib).
