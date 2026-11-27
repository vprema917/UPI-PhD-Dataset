"""
OBJECTIVE 5 - Regional inclusion, market concentration and fraud exposure (FY2021-22 to
FY2025-26); hypothesis tests H1-H5 and policy recommendations.

Data (official): NPCI state-wise UPI statistics (Jul 2023 - Mar 2026; 'Unclassified' kept
separate), NPCI UPI app statistics, Lok Sabha UPI-fraud data.
Methods: state shares and growth; Herfindahl-Hirschman index (HHI) and Gini across states with
a linear trend test; app concentration; fraud exposure = official fraud cases and amounts
relative to UPI volume and value, by financial year.
"""
import numpy as np
import pandas as pd
from scipy import stats
from common import TAB, load, save_fig, save_tab, plt, C, INK2

NE = ["ARUNACHAL PRADESH", "ASSAM", "MANIPUR", "MEGHALAYA", "MIZORAM", "NAGALAND", "SIKKIM", "TRIPURA"]


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())


def run():
    out = {}
    s = load("npci_statewise_monthly_2023_2026.csv", parse_dates=["Month"])
    w = s.pivot_table(index="Month", columns="State", values="Volume (Mn)", aggfunc="sum")
    uncl = w.pop("UNCLASSIFIED"); tot = w.sum(axis=1) + uncl
    sh = w.div(w.sum(axis=1), axis=0)
    conc = pd.DataFrame({"Classified volume (Mn)": w.sum(axis=1), "Unclassified share %": uncl / tot * 100,
                         "HHI (states)": (sh ** 2).sum(axis=1), "Gini (states)": w.apply(gini, axis=1),
                         "Top-5 states share %": sh.apply(lambda r: r.nlargest(5).sum(), axis=1) * 100,
                         "North-East share %": sh[NE].sum(axis=1) * 100}).reset_index()
    out["5a_concentration_monthly"] = save_tab(conc.round(5), "obj5_state_concentration_monthly")
    t = np.arange(len(conc)); lr = stats.linregress(t, conc["HHI (states)"]); lr2 = stats.linregress(t, conc["Top-5 states share %"])
    trend = pd.DataFrame([["HHI across states", lr.slope * 12, lr.pvalue], ["Top-5 states share (pp)", lr2.slope * 12, lr2.pvalue]],
                         columns=["Measure", "Change per year", "p-value (trend)"])
    out["5b_concentration_trend"] = save_tab(trend.round(6), "obj5_concentration_trend_test")
    a, b = w.loc["2023-07-01"], w.loc["2026-03-01"]
    st = pd.DataFrame({"Jul-2023 (Mn)": a, "Mar-2026 (Mn)": b, "Growth %": (b / a - 1) * 100,
                       "Share Jul-2023 %": a / a.sum() * 100, "Share Mar-2026 %": b / b.sum() * 100}).sort_values("Mar-2026 (Mn)", ascending=False)
    st["Change in share (pp)"] = st["Share Mar-2026 %"] - st["Share Jul-2023 %"]
    out["5c_state_growth"] = save_tab(st.reset_index().round(3), "obj5_state_growth")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    top = st.sort_values("Growth %", ascending=True).tail(12)
    ax[0].barh(top.index.str.title(), top["Growth %"], color=C[0], height=0.65); ax[0].set_title("Fastest-growing states/UTs, Jul-23 → Mar-26 (%)")
    ax[1].plot(conc.Month, conc["Top-5 states share %"], color=C[0], label="Top-5 states' share of classified volume")
    ax[1].plot(conc.Month, conc["Unclassified share %"], color=C[1], ls="--", label="Unclassified share of total")
    ax[1].set_title("Regional concentration of UPI (%)"); ax[1].legend(fontsize=8)
    ax[1].xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=[1, 7])); ax[1].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b-%y")); ax[1].tick_params(axis="x", rotation=30)
    save_fig(fig, "obj5_fig1_regional_inclusion")

    ap = load("npci_upi_apps_quarterly_2020_2026.csv", parse_dates=["Month"])
    ap["PhonePe + Google Pay share %"] = (ap.PhonePe + ap.GooglePay) / ap.totalVolMn * 100
    ap["Others share %"] = 100 - (ap.PhonePe + ap.GooglePay + ap.Paytm) / ap.totalVolMn * 100
    out["5d_app_concentration"] = save_tab(ap.round(2), "obj5_app_concentration")

    # fraud exposure, FY2021-22 to FY2025-26 (official)
    f = pd.read_csv(TAB / "obj2_fraud_intensity_loksabha.csv")
    fe = f[["FY", "Fraud incidents (lakh)", "Amount involved (Rs cr)", "Frauds per lakh transactions", "Fraud loss (bps of value)"]].copy()
    fe["Loss per ₹1 lakh of UPI value (Rs)"] = fe["Fraud loss (bps of value)"] * 10
    out["5e_fraud_exposure"] = save_tab(fe.round(4), "obj5_fraud_exposure_by_fy")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(fe.FY, fe["Fraud incidents (lakh)"], color=C[1], width=0.6); ax[0].set_title("UPI fraud cases (lakh; 2025-26 = Apr–Nov)")
    ax[1].plot(fe.FY, fe["Loss per ₹1 lakh of UPI value (Rs)"], marker="o", color=C[0]); ax[1].set_title("Fraud loss per ₹1 lakh of UPI value (₹)")
    save_fig(fig, "obj5_fig2_fraud_exposure")

    # hypotheses
    c1 = pd.read_csv(TAB / "obj1_interrupted_time_series.csv"); ch = pd.read_csv(TAB / "obj1_chow_tests.csv")
    nsig = (c1["Significant at 5%"] == "Yes").sum()
    k2 = pd.read_csv(TAB / "obj2_kruskal_wallis.csv").iloc[0]; o3 = pd.read_csv(TAB / "obj3_ols_p2m_growth_on_reliability.csv").iloc[1]
    t4 = pd.read_csv(TAB / "obj4_contested_share_test.csv").iloc[0]
    nols = int(pd.read_csv(TAB / "obj3_ols_p2m_growth_on_reliability.csv").iloc[3].Coefficient)
    pf = lambda p: "< 0.0001" if p < 1e-4 else f"= {p:.4f}"
    hyp = pd.DataFrame([
        ["H1", "Major policy and technology interventions caused a significant change in the growth trend of UPI transactions",
         "Interrupted time series and Chow test", f"{nsig} of {len(c1)} interventions significant; Chow p < 0.0001 at all {len(ch)} breaks",
         "Supported" if nsig > 0 else "Not supported"],
        ["H2", "Technical decline rates differ significantly across bank types (commercial, payments, RRB, small finance)",
         "Kruskal–Wallis test", f"H = {k2['H statistic']:.2f}, p {pf(k2['p-value'])}", "Supported" if k2["p-value"] < 0.05 else "Not supported"],
        ["H3", "Improvement in payment reliability (approval rate) is positively associated with P2M growth",
         f"OLS with month effects ({nols} months)", f"b = {o3.Coefficient:.2f}, p {pf(o3['p-value'])}", "Supported" if (o3["p-value"] < 0.05 and o3.Coefficient > 0) else "Not supported"],
        ["H4", "More than half of UPI disputes (chargebacks) are contested by the merchant's bank",
         "One-sample t-test (monthly share vs 50%)", f"mean {t4['Mean share %']:.1f}%, t = {t4.t:.2f}, p {pf(t4['p-value'])}", "Supported" if t4["p-value"] < 0.05 else "Not supported"],
        ["H5", "Regional concentration of UPI usage across states has declined (wider inclusion)",
         "Linear trend test on HHI (Jul 2023 – Mar 2026)", f"slope {trend.iloc[0,1]:+.4f}/yr, p {pf(trend.iloc[0,2])}",
         "Supported" if (trend.iloc[0, 2] < 0.05 and trend.iloc[0, 1] < 0) else ("Rejected (concentration rose)" if trend.iloc[0, 2] < 0.05 else "Not supported")],
    ], columns=["Hypothesis", "Statement (H₁)", "Test", "Result", "Decision (α = 0.05)"])
    out["5f_hypotheses"] = save_tab(hyp, "obj5_hypothesis_tests")

    pol = pd.DataFrame([
        ["NPCI", "Publish a merchant-identity registry API so apps can verify a QR code before payment", "Disputes: 21.6 lakh in FY2025-26 (O4)"],
        ["NPCI", "Reduce 'Unclassified' in state-wise data and publish decline-reason splits", f"Unclassified = {conc['Unclassified share %'].iloc[-1]:.0f}% of volume (O5)"],
        ["RBI", "Sandbox escrow and dispute-evidence smart contracts on UPI / e-Rupee rails", "71% of chargebacks are contested (O4)"],
        ["Banks", "Upgrade technical reliability of regional rural and small banks", "RRB TD ≈ 2.1% vs 0.5% commercial (O2)"],
        ["Banks / PSPs", "Use AI anomaly detection on daily decline data to flag outages early", "Isolation Forest flagged 18 bank-months (O2)"],
        ["Merchants / platforms", "Link fees to reliability and dispute risk by category (ODPM)", "Approval-rate gains raise P2M growth (O3)"],
        ["Government", "Pair UPI expansion with fraud awareness for new and vulnerable users", "10.64 lakh fraud cases, ₹805 cr, Apr–Nov 2025 (O5)"],
    ], columns=["Stakeholder", "Recommendation", "Evidence"])
    out["5g_policy"] = save_tab(pol, "obj5_policy_recommendations")
    summ = {"HHI across states trend": f"{trend.iloc[0,1]:+.4f}/yr (p {pf(trend.iloc[0,2])})",
            "Top-5 states share Jul-23 → Mar-26": f"{conc['Top-5 states share %'].iloc[0]:.1f}% → {conc['Top-5 states share %'].iloc[-1]:.1f}%",
            "North-East share Jul-23 → Mar-26": f"{conc['North-East share %'].iloc[0]:.2f}% → {conc['North-East share %'].iloc[-1]:.2f}%",
            "Unclassified share Jul-23 → Mar-26": f"{conc['Unclassified share %'].iloc[0]:.1f}% → {conc['Unclassified share %'].iloc[-1]:.1f}%",
            "PhonePe + Google Pay share Mar-26": f"{ap['PhonePe + Google Pay share %'].iloc[-1]:.1f}%",
            "Fraud loss per ₹1 lakh of value FY24 → FY26": f"₹{fe.iloc[2, 5]:.2f} → ₹{fe.iloc[4, 5]:.2f}",
            "Hypotheses supported": f"{(hyp['Decision (α = 0.05)'] == 'Supported').sum()} of 5"}
    return out, summ


if __name__ == "__main__":
    o, s = run()
    for k in ["5b_concentration_trend", "5c_state_growth", "5d_app_concentration", "5e_fraud_exposure", "5f_hypotheses"]:
        print(o[k].head(40).to_string(), "\n")
    for k, v in s.items(): print(k, ":", v)
