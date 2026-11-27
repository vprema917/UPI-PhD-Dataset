"""
OBJECTIVE 3 - P2M merchant demand across merchant categories, its drivers, and a
reliability- and risk-adjusted pricing index (ODPM).

Data (official, NPCI): P2P/P2M split (Apr 2020 - Mar 2026); merchant category (MCC) data,
top-20 categories (Apr 2022 - Mar 2026); remitter-bank approval and decline rates;
chargeback statistics.
Methods: growth and share analysis; k-means clustering of categories; Random Forest model of
monthly category growth (train Apr 2022 - Mar 2025, test Apr 2025 - Mar 2026); OLS test of
P2M growth on reliability and dispute rate; ODPM index Pt/Pb = 1 + alpha*Rt - gamma*Ft.
Sentiment (St) is not available from official sources and is excluded (beta = 0).
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from common import load, save_fig, save_tab, plt, C, INK2, SEED


def run():
    out = {}
    e = load("npci_ecosystem_monthly_2020_2026.csv", parse_dates=["Month"]).dropna(subset=["P2M volume (Mn)"])
    e["P2M share of volume %"] = e["P2M volume (Mn)"] / (e["P2M volume (Mn)"] + e["P2P volume (Mn)"]) * 100
    e["P2M share of value %"] = e["P2M value (Cr)"] / (e["P2M value (Cr)"] + e["P2P value (Cr)"]) * 100
    e["P2M avg ticket (Rs)"] = e["P2M value (Cr)"] * 1e7 / (e["P2M volume (Mn)"] * 1e6)
    e["P2P avg ticket (Rs)"] = e["P2P value (Cr)"] * 1e7 / (e["P2P volume (Mn)"] * 1e6)
    sh = e[e.Month.dt.month == 3][["Month", "P2M share of volume %", "P2M share of value %", "P2M avg ticket (Rs)", "P2P avg ticket (Rs)"]]
    sh = sh.drop_duplicates()
    out["3a_p2m_share"] = save_tab(sh.round(2), "obj3_p2m_share_march_each_year")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(e.Month, e["P2M share of volume %"], color=C[0], label="Share of volume"); ax[0].plot(e.Month, e["P2M share of value %"], color=C[1], label="Share of value")
    ax[0].set_title("P2M (merchant) share of UPI (%)"); ax[0].legend(fontsize=8)
    ax[1].plot(e.Month, e["P2M avg ticket (Rs)"], color=C[0], label="P2M"); ax[1].plot(e.Month, e["P2P avg ticket (Rs)"], color=C[1], label="P2P")
    ax[1].set_title("Average ticket size (₹)"); ax[1].legend(fontsize=8)
    save_fig(fig, "obj3_fig1_p2m_share_ticket")

    mc = load("npci_mcc_top20_monthly_2022_2026.csv", parse_dates=["Month"], dtype={"MCC": str})
    tot = mc[mc.MCC == "TOTAL_P2M"].set_index("Month")["Volume (Mn)"]; mc = mc[mc.MCC != "TOTAL_P2M"].copy()
    mc["Ticket (Rs)"] = mc["Value (Cr)"] * 1e7 / (mc["Volume (Mn)"] * 1e6)
    last = mc[mc.Month == mc.Month.max()].set_index("MCC"); base = mc[mc.Month == "2023-03-01"].set_index("MCC")
    cat = pd.DataFrame({"Category": last.Category, "Mar-2026 volume (Mn)": last["Volume (Mn)"],
                        "Share of P2M %": last["Volume (Mn)"] / tot.iloc[-1] * 100, "Avg ticket (Rs)": last["Ticket (Rs)"],
                        "3-yr volume CAGR % (Mar23-Mar26)": ((last["Volume (Mn)"] / base["Volume (Mn)"]) ** (1 / 3) - 1) * 100})
    g = mc.sort_values("Month").groupby("MCC")["Volume (Mn)"]
    cat["Volatility (sd of MoM %)"] = mc.sort_values("Month").groupby("MCC")["Volume (Mn)"].apply(lambda s: s.pct_change().std() * 100)
    cat = cat.dropna(subset=["3-yr volume CAGR % (Mar23-Mar26)"])
    Z = StandardScaler().fit_transform(np.column_stack([np.log(cat["Mar-2026 volume (Mn)"]), np.log(cat["Avg ticket (Rs)"]), cat["3-yr volume CAGR % (Mar23-Mar26)"]]))
    cat["Cluster"] = KMeans(3, n_init=20, random_state=SEED).fit_predict(Z)
    pr = cat.groupby("Cluster")[["Mar-2026 volume (Mn)", "Avg ticket (Rs)", "3-yr volume CAGR % (Mar23-Mar26)"]].mean()
    nm = {pr["Mar-2026 volume (Mn)"].idxmax(): "High-volume everyday"}
    rest = pr.drop(list(nm)); nm[rest["Avg ticket (Rs)"].idxmax()] = "High-value"
    for c in pr.index: nm.setdefault(c, "Fast-growing / emerging")
    cat["Segment"] = cat.Cluster.map(nm)
    out["3b_categories"] = save_tab(cat.sort_values("Mar-2026 volume (Mn)", ascending=False).reset_index().round(2), "obj3_merchant_categories")

    # Random Forest: monthly category growth
    rel = load("npci_ecosystem_monthly_2020_2026.csv", parse_dates=["Month"])[["Month", "Remitter approved %", "Remitter BD %", "Remitter TD %"]]
    cb = load("npci_chargebacks_monthly_2021_2026.csv", parse_dates=["Month"])[["Month", "Chargebacks per lakh txns"]]
    cb["Chargebacks per lakh txns"] = cb["Chargebacks per lakh txns"].interpolate()
    d = mc.sort_values(["MCC", "Month"]).copy()
    d["y"] = np.log(d["Volume (Mn)"]); d["dy"] = d.groupby("MCC").y.diff(); d["dy_lag1"] = d.groupby("MCC").dy.shift(1)
    d["dy_lag12"] = d.groupby("MCC").dy.shift(12); d = d.merge(rel, on="Month").merge(cb, on="Month")
    d["month"] = d.Month.dt.month; d["log_ticket"] = np.log(d["Ticket (Rs)"]); d["seg"] = d.MCC.map(cat.Segment).astype("category").cat.codes
    feats = ["dy_lag1", "dy_lag12", "month", "log_ticket", "seg", "Remitter approved %", "Remitter TD %", "Remitter BD %", "Chargebacks per lakh txns"]
    d = d.dropna(subset=feats + ["dy"])
    tr = d[d.Month < "2025-04-01"]; te = d[d.Month >= "2025-04-01"]
    rf = RandomForestRegressor(600, min_samples_leaf=4, random_state=SEED, n_jobs=-1).fit(tr[feats], tr.dy)
    ph = rf.predict(te[feats]); lvl_hat = np.exp(te.y - te.dy + ph)
    perf = pd.DataFrame([["Training rows", len(tr)], ["Test rows", len(te)], ["Test R² (monthly growth)", r2_score(te.dy, ph)],
                         ["Test R² (volume level)", r2_score(te["Volume (Mn)"], lvl_hat)],
                         ["Test MAPE % (volume level)", np.mean(np.abs(lvl_hat / te["Volume (Mn)"] - 1)) * 100]], columns=["Metric", "Value"])
    out["3c_rf_performance"] = save_tab(perf.round(4), "obj3_rf_performance")
    imp = pd.DataFrame({"Driver": feats, "Importance": rf.feature_importances_}).sort_values("Importance", ascending=False)
    out["3d_rf_importance"] = save_tab(imp.round(4), "obj3_rf_driver_importance")

    # OLS: total P2M monthly growth on reliability and dispute rate (with month effects)
    t = e.merge(cb, on="Month", how="left").sort_values("Month")
    t["g"] = np.log(t["P2M volume (Mn)"]).diff() * 100; t["dAppr"] = t["Remitter approved %"].diff(); t["dTD"] = t["Remitter TD %"].diff()
    t = t.dropna(subset=["g", "dAppr", "dTD"])
    X = np.column_stack([np.ones(len(t)), t.dAppr, t.dTD] + [(t.Month.dt.month == k).astype(float) for k in range(2, 13)])
    b, *_ = np.linalg.lstsq(X, t.g.values, rcond=None); res = t.g.values - X @ b
    s2 = res @ res / (len(t) - X.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    tv = b / se; pv = 2 * stats.t.sf(np.abs(tv), len(t) - X.shape[1]); r2 = 1 - res @ res / ((t.g - t.g.mean()) @ (t.g - t.g.mean()))
    ols = pd.DataFrame({"Variable": ["Intercept", "Change in approval rate (pp)", "Change in technical decline rate (pp)"],
                        "Coefficient": b[:3], "Std error": se[:3], "t": tv[:3], "p-value": pv[:3]})
    ols.loc[len(ols)] = ["Observations / R² (with month effects)", len(t), r2, np.nan, np.nan]
    out["3e_ols_p2m_growth"] = save_tab(ols.round(4), "obj3_ols_p2m_growth_on_reliability")

    # ODPM index with official Rt and Ft
    o = rel.merge(cb, on="Month", how="inner").sort_values("Month")
    o["R_t"] = (o["Remitter approved %"] - o["Remitter approved %"].min()) / (o["Remitter approved %"].max() - o["Remitter approved %"].min())
    o["F_t"] = 0.4 * (o["Chargebacks per lakh txns"] - o["Chargebacks per lakh txns"].min()) / (o["Chargebacks per lakh txns"].max() - o["Chargebacks per lakh txns"].min())
    for a, gm, lab in [(0.5, 0.5, "low"), (1.0, 1.0, "mid"), (1.2, 1.2, "high")]:
        raw = 1 + a * o.R_t - gm * o.F_t; o[f"ODPM factor ({lab}: α=γ={a})"] = raw / raw.mean()
    out["3f_odpm_index"] = save_tab(o[["Month", "Remitter approved %", "Chargebacks per lakh txns", "R_t", "F_t"] + [c for c in o.columns if c.startswith("ODPM")]].round(4), "obj3_odpm_index_monthly")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].barh(imp.Driver[::-1], imp.Importance[::-1], color=C[0], height=0.6); ax[0].set_title("Random Forest drivers of category growth")
    for i, c in enumerate([c for c in o.columns if c.startswith("ODPM")]):
        ax[1].plot(o.Month, o[c], color=C[i], lw=1.6, label=c.replace("ODPM factor ", ""))
    ax[1].axhline(1, color=INK2, lw=0.8, ls=":"); ax[1].set_title("ODPM price factor index (1 = average fee)"); ax[1].legend(fontsize=8)
    save_fig(fig, "obj3_fig2_drivers_odpm")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, (sname, gg) in enumerate(cat.groupby("Segment")):
        ax.scatter(gg["Avg ticket (Rs)"], gg["Mar-2026 volume (Mn)"], s=40 + gg["3-yr volume CAGR % (Mar23-Mar26)"].clip(0) * 3, color=C[i], label=sname, edgecolor="#fcfcfb", lw=1.2)
    for _, r in cat.sort_values("Mar-2026 volume (Mn)", ascending=False).head(6).iterrows():
        ax.annotate(r.Category.split(",")[0][:22], (r["Avg ticket (Rs)"], r["Mar-2026 volume (Mn)"]), xytext=(5, 4), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Average ticket (₹, log)"); ax.set_ylabel("Volume Mar 2026 (Mn, log)")
    ax.set_title("Merchant categories: k-means segments (bubble = 3-year growth)"); ax.legend(fontsize=8)
    save_fig(fig, "obj3_fig3_category_segments")

    top = cat.sort_values("Mar-2026 volume (Mn)", ascending=False).iloc[0]
    s = {"P2M share of volume Apr-2020 → Mar-2026": f"{e['P2M share of volume %'].iloc[0]:.1f}% → {e['P2M share of volume %'].iloc[-1]:.1f}%",
         "P2M avg ticket Mar-2026": f"₹{e['P2M avg ticket (Rs)'].iloc[-1]:.0f} (P2P ₹{e['P2P avg ticket (Rs)'].iloc[-1]:.0f})",
         "Largest category": f"{top.Category} – {top['Share of P2M %']:.1f}% of P2M",
         "RF test R² (volume level) / MAPE": f"{perf.iloc[3,1]:.3f} / {perf.iloc[4,1]:.2f}%",
         "Top RF driver": imp.iloc[0].Driver,
         "OLS: approval-rate change → P2M growth": f"b = {b[1]:.3f}, p = {pv[1]:.4f}",
         "OLS: TD change → P2M growth": f"b = {b[2]:.3f}, p = {pv[2]:.4f}"}
    return out, s


if __name__ == "__main__":
    o, s = run()
    for k in ["3a_p2m_share", "3b_categories", "3c_rf_performance", "3d_rf_importance", "3e_ols_p2m_growth"]:
        print(o[k].to_string(), "\n")
    for k, v in s.items(): print(k, ":", v)
