# Objective 1: Growth phases of UPI (FY2016-17 to FY2025-26) and impact of policy and technology interventions

Study period: April 2016 – March 2026 (each dataset starts when NPCI began publishing it).

## Input data (`data/`)

| File | Description | Period | Source | Rows |
|---|---|---|---|---|
| npci_upi_monthly_2016_2026.csv | UPI monthly volume, value and banks live | Apr 2016 – Mar 2026 | NPCI – UPI Product Statistics | 120 |

## Results (`results/`)

Tables produced by `code/obj1_growth_phases.py`.

- obj1_break_selection_bic.csv (6 rows)
- obj1_cagr.csv (4 rows)
- obj1_chow_tests.csv (3 rows)
- obj1_demonetisation_months.csv (4 rows)
- obj1_fy_growth.csv (10 rows)
- obj1_growth_phases.csv (4 rows)
- obj1_interrupted_time_series.csv (5 rows)

## Reproduce

Place the CSV files in a `data/` folder next to `code/` and run `python code/obj1_growth_phases.py` (requires pandas, numpy, scikit-learn, statsmodels, matplotlib).
