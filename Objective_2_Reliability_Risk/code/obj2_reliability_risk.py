"""
OBJECTIVE 2 - Reliability and fraud/dispute risk in the UPI ecosystem, using AI-based
anomaly detection and clustering of member banks.

Data (all official):
  NPCI Top-50 member performance, remitter & beneficiary banks (Jan 2020 - Mar 2026)
  NPCI chargeback statistics (Mar 2021 - Mar 2026)
  Lok Sabha Unstarred Q. 2481 (15 Dec 2025): UPI frauds FY2021-22 to FY2025-26 (Apr-Nov)
Methods: trend analysis; fraud and dispute intensity; Isolation Forest anomaly detection on
bank-month reliability; k-means clustering of 54 remitter banks (silhouette); Kruskal-Wallis test.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from common import load, save_fig, save_tab, plt, C, INK2, SEED


def fy(d): return f"{d.year}-{str(d.year + 1)[2:]}" if d.month >= 4 else f"{d.year - 1}-{str(d.year)[2:]}"


def run():
    out = {}
    e = load("npci_ecosystem_monthly_2020_2026.csv", parse_dates=["Month"]); e["FY"] = e.Month.apply(fy)
    m = load("npci_upi_monthly_2016_2026.csv", parse_dates=["Month"]); m["FY"] = m.Month.apply(fy)
    cb = load("npci_chargebacks_monthly_2021_2026.csv", parse_dates=["Month"]); cb["FY"] = cb.Month.apply(fy)

    # 2a reliability by FY
    rel = e.groupby("FY").agg(**{"Remitter approved %": ("Remitter approved %", "mean"), "Remitter BD %": ("Remitter BD %", "mean"),
                                 "Remitter TD %": ("Remitter TD %", "mean"), "Beneficiary approved %": ("Beneficiary approved %", "mean"),
                                 "Beneficiary TD %": ("Beneficiary TD %", "mean"), "Months": ("Month", "count")}).reset_index()
    out["2a_reliability_by_FY"] = save_tab(rel.round(3), "obj2_reliability_by_fy")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(e.Month, e["Remitter TD %"], color=C[0], lw=1.6, label="Technical decline (TD)")
    ax[0].set_title("Remitter-bank technical decline rate (%)"); ax[0].legend(fontsize=8)
    ax[1].plot(e.Month, e["Remitter BD %"], color=C[1], lw=1.6, label="Business decline (BD)")
    ax[1].set_title("Remitter-bank business decline rate (%)"); ax[1].legend(fontsize=8)
    save_fig(fig, "obj2_fig1_reliability_trend")

    # 2b fraud intensity (Lok Sabha) relative to NPCI volume/value
    f = load("loksabha_upi_frauds_FY2022_2026.csv")
    vol = m.groupby("FY")[["Volume (Mn)", "Value (Cr)"]].sum()
    v2526 = m[(m.Month >= "2025-04-01") & (m.Month <= "2025-11-01")][["Volume (Mn)", "Value (Cr)"]].sum()
    vol.loc["2025-26"] = v2526
    f["UPI volume (Mn)"] = f.FY.map(vol["Volume (Mn)"]); f["UPI value (Cr)"] = f.FY.map(vol["Value (Cr)"])
    f["Frauds per lakh transactions"] = f.incidents_lakh * 1e5 / (f["UPI volume (Mn)"] * 1e6 / 1e5)
    f["Fraud loss (bps of value)"] = f.amount_cr / f["UPI value (Cr)"] * 1e4
    f["Avg loss per fraud (Rs)"] = f.amount_cr * 1e7 / (f.incidents_lakh * 1e5)
    f = f.rename(columns={"incidents_lakh": "Fraud incidents (lakh)", "amount_cr": "Amount involved (Rs cr)"})
    out["2b_fraud_intensity"] = save_tab(f.drop(columns="months").round(4), "obj2_fraud_intensity_loksabha")

    # 2c dispute (chargeback) intensity
    cbfy = cb.groupby("FY").agg(**{"Chargebacks received": ("Chargebacks received", "sum"), "Chargebacks accepted": ("Chargebacks accepted", "sum"),
                                   "Representments": ("Representments raised", "sum"), "Txns": ("Transactions (count)", "sum"),
                                   "Months": ("Chargebacks received", "count")}).reset_index()
    cbfy["Chargebacks per lakh txns"] = cbfy["Chargebacks received"] / cbfy.Txns * 1e5
    cbfy["Acceptance %"] = cbfy["Chargebacks accepted"] / cbfy["Chargebacks received"] * 100
    out["2c_chargebacks_by_FY"] = save_tab(cbfy.round(3), "obj2_chargebacks_by_fy")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(f.FY, f["Frauds per lakh transactions"], color=C[1], width=0.6); ax[0].set_title("UPI frauds per lakh transactions (Lok Sabha ÷ NPCI)")
    ax[1].plot(cb.Month, cb["Chargebacks per lakh txns"], color=C[0]); ax[1].set_title("Chargebacks per lakh UPI transactions (NPCI)")
    save_fig(fig, "obj2_fig2_fraud_dispute_intensity")

    # 2d Isolation Forest on bank-month panel
    p = load("npci_remitter_top8_panel_2020_2026.csv", parse_dates=["Month"]).sort_values(["Bank", "Month"])
    p["dTD"] = p.groupby("Bank")["TD %"].diff(); p["dBD"] = p.groupby("Bank")["BD %"].diff(); p = p.dropna()
    X = StandardScaler().fit_transform(p[["TD %", "BD %", "dTD", "dBD"]])
    iso = IsolationForest(n_estimators=500, contamination=0.03, random_state=SEED).fit(X)
    p["anomaly_score"] = -iso.score_samples(X); p["Anomaly"] = iso.predict(X) == -1
    an = p[p.Anomaly].sort_values("anomaly_score", ascending=False).copy()
    out["2d_anomalies"] = save_tab(an[["Month", "Bank", "Volume (Mn)", "TD %", "BD %", "anomaly_score"]].round(3), "obj2_isolation_forest_anomalies")
    an["Year"] = an.Month.dt.year
    out["2d_anomalies_by_year"] = save_tab(an.groupby("Year").size().reindex(range(2020, 2027), fill_value=0).rename("Anomalous bank-months").reset_index(), "obj2_anomalies_by_year")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, (b, g) in enumerate(p.groupby("Bank")):
        ax.plot(g.Month, g["TD %"], color=C[i % len(C)], lw=1, alpha=0.75, label=b)
    ax.scatter(an.Month, an["TD %"], s=60, facecolor="none", edgecolor="#0b0b0b", lw=1.4, label="Flagged anomaly", zorder=5)
    ax.set_title("Technical decline rate of top-8 remitter banks, with Isolation Forest anomalies (%)"); ax.legend(ncol=5, fontsize=7)
    save_fig(fig, "obj2_fig3_anomalies")

    # 2e k-means clustering of banks
    rb = load("npci_remitter_banks_FY2025-26.csv"); rb = rb[rb["Debit reversal success %"] > 0].copy()
    feats = ["Approved %", "BD %", "TD %", "Debit reversal success %"]
    Z = StandardScaler().fit_transform(np.column_stack([np.log(rb["Avg monthly volume (Mn)"]), rb[feats]]))
    sil = {k: silhouette_score(Z, KMeans(k, n_init=20, random_state=SEED).fit_predict(Z)) for k in range(2, 7)}
    k = max(sil, key=sil.get); rb["Cluster"] = KMeans(k, n_init=20, random_state=SEED).fit_predict(Z)
    prof = rb.groupby("Cluster").agg(Banks=("Bank", "count"), **{f: (f, "mean") for f in ["Avg monthly volume (Mn)"] + feats},
                                     Examples=("Bank", lambda s: ", ".join(s.head(3)))).reset_index()
    nm = {}
    nm[prof.loc[prof["TD %"].idxmax(), "Cluster"]] = "High technical-decline banks"
    nm[prof.loc[prof["BD %"].idxmax(), "Cluster"]] = "High business-decline banks"
    for c in prof.Cluster:
        nm.setdefault(c, "Reliable banks" if len(nm) == 2 else f"Segment {c}")
    prof.insert(1, "Segment", prof.Cluster.map(nm)); rb["Segment"] = rb.Cluster.map(nm)
    out["2e_bank_clusters"] = save_tab(prof.sort_values("TD %").round(3), "obj2_bank_clusters")
    out["2e_silhouette"] = save_tab(pd.DataFrame({"k": list(sil), "Silhouette": list(sil.values())}).round(4), "obj2_silhouette")
    out["2e_banks_with_cluster"] = save_tab(rb.round(3), "obj2_banks_with_cluster")
    bt = rb.groupby("Bank type").agg(Banks=("Bank", "count"), **{f: (f, "mean") for f in feats}).reset_index()
    out["2f_by_bank_type"] = save_tab(bt.round(3), "obj2_reliability_by_bank_type")
    kw = stats.kruskal(*[g["TD %"].values for _, g in rb.groupby("Bank type") if len(g) >= 3])
    kw2 = stats.kruskal(*[g["Debit reversal success %"].values for _, g in rb.groupby("Bank type") if len(g) >= 3])
    out["2g_kruskal"] = save_tab(pd.DataFrame([["TD % by bank type", kw.statistic, kw.pvalue], ["Debit reversal success % by bank type", kw2.statistic, kw2.pvalue]],
                                              columns=["Test", "H statistic", "p-value"]).round(5), "obj2_kruskal_wallis")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (s, g) in enumerate(rb.groupby("Segment")):
        ax.scatter(g["TD %"], g["Debit reversal success %"], s=20 + np.sqrt(g["Avg monthly volume (Mn)"]) * 6, color=C[i], alpha=0.8,
                   edgecolor="#fcfcfb", lw=1.2, label=f"{s} ({len(g)})")
    ax.set_xlabel("Technical decline %"); ax.set_ylabel("Debit reversal success %"); ax.set_title("k-means segments of 54 remitter banks, FY2025-26")
    ax.legend(fontsize=8); save_fig(fig, "obj2_fig4_bank_clusters")

    r22 = e[e.FY == "2021-22"]["Remitter TD %"]; r26 = e[e.FY == "2025-26"]["Remitter TD %"]
    mw = stats.mannwhitneyu(r22, r26, alternative="greater")
    out["2h_td_change_test"] = save_tab(pd.DataFrame([["Remitter TD % FY2021-22 vs FY2025-26", r22.mean(), r26.mean(), mw.statistic, mw.pvalue]],
                                                     columns=["Test", "Mean FY22", "Mean FY26", "U", "p-value"]).round(5), "obj2_td_change_test")
    s = {"Remitter TD %, FY2021-22 → FY2025-26": f"{r22.mean():.2f}% → {r26.mean():.2f}% (Mann-Whitney p {mw.pvalue:.4f})",
         "Remitter BD %, FY2021-22 → FY2025-26": f"{e[e.FY=='2021-22']['Remitter BD %'].mean():.2f}% → {e[e.FY=='2025-26']['Remitter BD %'].mean():.2f}%",
         "Frauds per lakh txns FY22 / FY24 / FY26(Apr-Nov)": " / ".join(f"{x:.2f}" for x in f.set_index('FY').loc[['2021-22','2023-24','2025-26'], 'Frauds per lakh transactions']),
         "Fraud loss bps of value FY24 / FY25": " / ".join(f"{x:.3f}" for x in f.set_index('FY').loc[['2023-24','2024-25'], 'Fraud loss (bps of value)']),
         "Chargebacks per lakh, FY23 / FY26": " / ".join(f"{x:.2f}" for x in cbfy.set_index('FY').loc[['2022-23','2025-26'], 'Chargebacks per lakh txns']),
         "Isolation Forest anomalies (bank-months)": f"{len(an)} of {len(p)}",
         "Bank clusters": f"k = {k} (silhouette {sil[k]:.3f})",
         "Kruskal-Wallis TD by bank type": f"H = {kw.statistic:.2f}, p = {kw.pvalue:.4f}"}
    return out, s


if __name__ == "__main__":
    o, s = run()
    for k in ["2a_reliability_by_FY", "2b_fraud_intensity", "2c_chargebacks_by_FY", "2d_anomalies_by_year", "2e_bank_clusters", "2f_by_bank_type", "2g_kruskal", "2h_td_change_test"]:
        print(o[k].to_string(), "\n")
    print(o["2d_anomalies"].head(10).to_string())
    for k, v in s.items(): print(k, ":", v)
