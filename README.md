# UPI-AOOF-Dataset

Data and results for the Ph.D. study **"An Artificial Intelligence and Blockchain Framework for Secure and Fair UPI Payments: An Empirical Study of E-Commerce in India"** by V. Prema Kumari, Department of Commerce, SRM Institute of Science and Technology (SRMIST), Kattankulathur.

All input data are official: National Payments Corporation of India (NPCI) statistics and the Ministry of Finance reply to Lok Sabha Unstarred Question 2481 (15 December 2025). Study period: April 2016 – March 2026.

| Folder | Objective |
|---|---|
| [Objective_1_Growth_Phases](Objective_1_Growth_Phases) | Objective 1: Growth phases of UPI (FY2016-17 to FY2025-26) and impact of policy and technology interventions |
| [Objective_2_Reliability_Risk](Objective_2_Reliability_Risk) | Objective 2: Payment reliability, fraud and dispute risk of UPI member banks (Isolation Forest, k-means) |
| [Objective_3_Merchant_Demand_ODPM](Objective_3_Merchant_Demand_ODPM) | Objective 3: P2M demand, its drivers and the Optimised Dynamic Pricing Model (ODPM) |
| [Objective_4_Blockchain_Framework](Objective_4_Blockchain_Framework) | Objective 4: Blockchain smart-contract framework as a layer on top of UPI |
| [Objective_5_Regional_Inclusion](Objective_5_Regional_Inclusion) | Objective 5: Regional inclusion, fraud exposure, hypothesis tests and policy |

Each folder has `data/` (official input data), `results/` (tables computed in Python), `code/` (the Python script) and `figures/`.

## Sources

| File | Description | Period | Source |
|---|---|---|---|
| npci_upi_monthly_2016_2026.csv | UPI monthly volume, value and banks live | Apr 2016 – Mar 2026 | NPCI – UPI Product Statistics |
| npci_ecosystem_monthly_2020_2026.csv | P2P / P2M split and remitter / beneficiary approval, business decline and technical decline | Jan 2020 – Mar 2026 | NPCI – UPI Ecosystem Statistics |
| npci_remitter_banks_FY2025-26.csv | Performance of 54 remitter banks (12-month averages) | FY2025-26 | NPCI – UPI Member Bank Performance |
| npci_remitter_top8_panel_2020_2026.csv | Monthly volume, business and technical decline of the 8 largest remitter banks | Jan 2020 – Mar 2026 | NPCI – Top Remitter Banks |
| npci_chargebacks_monthly_2021_2026.csv | UPI chargebacks (disputes): received, contested, accepted | Mar 2021 – Mar 2026 | NPCI – UPI Chargeback Statistics |
| npci_chargebacks_by_bank_FY2025-26.csv | Chargebacks received and accepted by bank | FY2025-26 | NPCI – UPI Chargeback Statistics (bank-wise) |
| npci_mcc_top20_monthly_2022_2026.csv | Volume and value of the top 20 Merchant Category Codes | Apr 2022 – Mar 2026 | NPCI – Merchant Category Classification |
| npci_statewise_monthly_2023_2026.csv | State-wise UPI volume | Jul 2023 – Mar 2026 | NPCI – UPI Statewise Statistics |
| npci_upi_apps_quarterly_2020_2026.csv | UPI application volumes (quarter-end months) | Dec 2020 – Mar 2026 | NPCI – UPI Ecosystem Statistics (Apps) |
| loksabha_upi_frauds_FY2022_2026.csv | UPI fraud cases and amount | FY2021-22 – FY2025-26 (Apr–Nov) | Lok Sabha USQ 2481, Ministry of Finance, 15 Dec 2025 |
