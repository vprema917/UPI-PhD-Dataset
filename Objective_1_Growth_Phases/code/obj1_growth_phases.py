"""
OBJECTIVE 1 - To analyse the growth phases of UPI transactions from FY2016-17 to FY2025-26
and evaluate the impact of major policy and technology interventions on its growth.

Data: NPCI UPI Product Statistics, monthly, April 2016 - March 2026 (120 months,
ten complete financial years), npci.org.in.

Methods
  1. Year-on-year growth and Compound Annual Growth Rate (CAGR) by financial year and by phase.
  2. Structural break search (Bai and Perron, 1998, 2003): the monthly log-volume series is
     split into segments, each with its own linear trend, and the break months that give the
     smallest residual sum of squares are found by dynamic programming (minimum segment
     12 months). The number of breaks is chosen by the Bayesian Information Criterion (BIC).
     Each segment is a growth phase; its slope gives the phase's growth rate.
  3. Chow test (Chow, 1960) at each detected break: are the trends before and after equal?
  4. Interrupted Time Series (ITS) analysis (segmented regression) of each intervention,
     12 months before and 12 months after the event:
         ln(V_t) = b0 + b1*t + b2*D_t + b3*(t - T)*D_t + e_t
     D_t = 1 from the intervention month T onward. b2 = immediate level change,
     b3 = change in the monthly growth rate. Newey-West standard errors (lag 3).
"""
import numpy as np
import pandas as pd
from scipy import stats
from common import load, save_fig, save_tab, plt, C, INK2

START, END = pd.Timestamp("2016-04-01"), pd.Timestamp("2026-03-01")
EVENTS = [  # (name, intervention month, source)
    ("UPI 2.0 launched (overdraft, mandates, invoice in inbox)", "2018-08-01", "NPCI press release, 16 Aug 2018"),
    ("Zero Merchant Discount Rate (MDR) on UPI and RuPay", "2020-01-01", "Government of India, effective 1 Jan 2020"),
    ("COVID-19 national lockdown", "2020-04-01", "Lockdown from 25 Mar 2020"),
    ("UPI123Pay for feature phones", "2022-03-01", "Launched by RBI Governor, 8 Mar 2022"),
    ("UPI Lite and RuPay credit cards on UPI", "2022-09-01", "NPCI press release, Sep 2022"),
]


def fy(d): return f"{d.year}-{str(d.year + 1)[2:]}" if d.month >= 4 else f"{d.year - 1}-{str(d.year)[2:]}"


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b
    return b, e


def newey_west(X, e, lag=3):
    n, k = X.shape; XtXi = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, lag + 1):
        w = 1 - l / (lag + 1); G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None]); S += w * (G + G.T)
    return np.sqrt(np.diag(XtXi @ S @ XtXi))


def seg_ssr(y, i, j):
    """SSR of a linear trend fitted to y[i:j]."""
    t = np.arange(i, j, dtype=float); X = np.column_stack([np.ones(j - i), t])
    _, e = ols(X, y[i:j]); return float(e @ e)


def bai_perron(y, h=12, max_breaks=5):
    n = len(y); S = np.full((n + 1, n + 1), np.inf)
    for i in range(n):
        for j in range(i + h, n + 1): S[i, j] = seg_ssr(y, i, j)
    best = {}
    cost = {0: S[0].copy()}; arg = {}
    for m in range(1, max_breaks + 1):
        c = np.full(n + 1, np.inf); a = np.zeros(n + 1, int)
        for j in range((m + 1) * h, n + 1):
            cand = [cost[m - 1][k] + S[k, j] for k in range(m * h, j - h + 1)]
            if cand: k = int(np.argmin(cand)); c[j] = cand[k]; a[j] = m * h + k
        cost[m] = c; arg[m] = a
    for m in range(0, max_breaks + 1):
        ssr = cost[m][n]; k = 2 * (m + 1) + m
        bic = n * np.log(ssr / n) + k * np.log(n)
        bk = []; j = n
        for mm in range(m, 0, -1): j = arg[mm][j]; bk.append(j)
        best[m] = (ssr, bic, sorted(bk))
    return best


def chow(y, k_break, lo, hi):
    """Chow F test for a break at index k_break, using y[lo:hi]."""
    t = np.arange(lo, hi, dtype=float); X = np.column_stack([np.ones(hi - lo), t])
    _, e = ols(X, y[lo:hi]); r = e @ e
    s1 = seg_ssr(y, lo, k_break); s2 = seg_ssr(y, k_break, hi); k = 2; n = hi - lo
    F = ((r - (s1 + s2)) / k) / ((s1 + s2) / (n - 2 * k))
    return F, stats.f.sf(F, k, n - 2 * k)


def run():
    out = {}
    m = load("npci_upi_monthly_2016_2026.csv", parse_dates=["Month"])
    m = m[(m.Month >= START) & (m.Month <= END)].reset_index(drop=True); m["FY"] = m.Month.apply(fy)

    # 1a. financial-year growth
    g = m.groupby("FY").agg(Months=("Month", "count"), Volume_Mn=("Volume (Mn)", "sum"), Value_Cr=("Value (Cr)", "sum"),
                            Banks_live_end=("Banks live", "last")).reset_index()
    g["Volume growth %"] = g.Volume_Mn.pct_change() * 100; g["Value growth %"] = g.Value_Cr.pct_change() * 100
    g["Avg ticket (Rs)"] = g.Value_Cr * 1e7 / (g.Volume_Mn * 1e6)
    out["1a_FY_growth"] = save_tab(g.round(2), "obj1_fy_growth")
    v, w = g.set_index("FY").Volume_Mn, g.set_index("FY").Value_Cr
    cg = lambda s, a, b, n: ((s[b] / s[a]) ** (1 / n) - 1) * 100

    # 2. structural breaks on monthly log volume (from the first month with transactions)
    d = m[m["Volume (Mn)"] > 0].reset_index(drop=True); y = np.log(d["Volume (Mn)"].values)
    bp = bai_perron(y)
    sel = pd.DataFrame([[k, s, b, ", ".join(d.Month[i].strftime("%b %Y") for i in br)] for k, (s, b, br) in bp.items()],
                       columns=["Breaks", "Residual sum of squares", "BIC", "Break months"])
    out["1b_break_selection"] = save_tab(sel.round(3), "obj1_break_selection_bic")
    mb = int(sel.loc[sel.BIC.idxmin(), "Breaks"]); brk = bp[mb][2]
    edges = [0] + brk + [len(y)]; rows = []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        t = np.arange(a, b, dtype=float); bb, _ = ols(np.column_stack([np.ones(b - a), t]), y[a:b])
        v0, v1 = d["Volume (Mn)"].iloc[a], d["Volume (Mn)"].iloc[b - 1]
        rows.append([f"Phase {i + 1}", d.Month[a].strftime("%b %Y"), d.Month[b - 1].strftime("%b %Y"), b - a,
                     bb[1] * 100, (np.exp(12 * bb[1]) - 1) * 100, v0, v1])
    ph = pd.DataFrame(rows, columns=["Phase", "From", "To", "Months", "Trend growth per month %", "Trend growth per year %",
                                     "Volume first month (Mn)", "Volume last month (Mn)"])
    names = {0: "Launch and early adoption", len(ph) - 1: "Maturity"}
    ph.insert(1, "Name", [names.get(i, "Rapid expansion" if i == 1 else "Steady expansion") for i in range(len(ph))])
    out["1c_growth_phases"] = save_tab(ph.round(2), "obj1_growth_phases")
    ch = []
    for i, k in enumerate(brk):
        F, p = chow(y, k, edges[i], edges[i + 2]); ch.append([d.Month[k].strftime("%b %Y"), F, p])
    out["1d_chow"] = save_tab(pd.DataFrame(ch, columns=["Break month", "Chow F", "p-value"]).round(5), "obj1_chow_tests")

    # 1e. CAGR overall and by phase (financial years)
    cagr = pd.DataFrame([[p, a, b, n, cg(v, a, b, n), cg(w, a, b, n)] for p, a, b, n in [
        ("Whole period", "2016-17", "2025-26", 9), ("FY2017-18 to FY2019-20", "2017-18", "2019-20", 2),
        ("FY2019-20 to FY2022-23", "2019-20", "2022-23", 3), ("FY2022-23 to FY2025-26", "2022-23", "2025-26", 3)]],
        columns=["Period", "From FY", "To FY", "Years", "Volume CAGR %", "Value CAGR %"]).round(2)
    out["1e_CAGR"] = save_tab(cagr, "obj1_cagr")

    # 3. Interrupted Time Series for each intervention (12 months before, 12 after)
    its = []; full = m.set_index("Month")["Volume (Mn)"]
    for name, mon, src in EVENTS:
        T = pd.Timestamp(mon); win = full[(full.index >= T - pd.DateOffset(months=12)) & (full.index <= T + pd.DateOffset(months=11))]
        yy = np.log(win.values); t = np.arange(len(win), dtype=float); T0 = 12
        D = (t >= T0).astype(float); X = np.column_stack([np.ones(len(t)), t, D, (t - T0) * D])
        b, e = ols(X, yy); se = newey_west(X, e); tv = b / se; p = 2 * stats.t.sf(np.abs(tv), len(t) - 4)
        pre = win.iloc[:12].sum(); post = win.iloc[12:].sum()
        its.append([name, T.strftime("%b %Y"), src, b[1] * 100, (b[1] + b[3]) * 100, b[3] * 100, p[3], (np.exp(b[2]) - 1) * 100, p[2],
                    (post / pre - 1) * 100])
    it = pd.DataFrame(its, columns=["Intervention", "Month (T)", "Source", "Growth per month before %", "Growth per month after %",
                                    "Change in growth per month (b3, pp)", "p-value (b3)", "Immediate level change (b2, %)", "p-value (b2)",
                                    "12 months after vs 12 before (volume %)"])
    it["Significant at 5%"] = np.where((it["p-value (b3)"] < 0.05) | (it["p-value (b2)"] < 0.05), "Yes", "No")
    out["1f_ITS"] = save_tab(it.round(4), "obj1_interrupted_time_series")
    # demonetisation: too few months before for ITS, so descriptive only
    demo = full.loc["2016-10-01":"2017-01-01"]
    out["1g_demonetisation"] = save_tab(pd.DataFrame({"Month": demo.index.strftime("%b %Y"), "Volume (Mn)": demo.values}),
                                        "obj1_demonetisation_months")

    # figures
    full12 = g[g.Months == 12]; x = np.arange(len(full12))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(x, full12.Volume_Mn / 1000, color=C[0], width=0.7); ax[0].set_xticks(x, full12.FY, rotation=45)
    ax[0].set_title("UPI annual transaction volume (billion)")
    ax[1].plot(full12.FY[1:], full12["Volume growth %"][1:], marker="o", color=C[1]); ax[1].set_yscale("log")
    ax[1].set_title("Year-on-year volume growth (%, log scale)"); ax[1].tick_params(axis="x", rotation=45)
    save_fig(fig, "obj1_fig1_annual_growth", "Source: NPCI, UPI Product Statistics")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(d.Month, d["Volume (Mn)"], color=INK2, lw=1.2, label="Monthly volume (NPCI)")
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        t = np.arange(a, b, dtype=float); bb, _ = ols(np.column_stack([np.ones(b - a), t]), y[a:b])
        ax.plot(d.Month[a:b], np.exp(bb[0] + bb[1] * t), color=C[i], lw=2.4, label=f"Phase {i + 1}: {ph.Name[i]}")
    for k in brk: ax.axvline(d.Month[k], color=INK2, ls=":", lw=1)
    ax.set_yscale("log"); ax.set_ylabel("Transactions per month (Mn, log)")
    ax.set_title("Growth phases of UPI found by the structural break test"); ax.legend(fontsize=8)
    save_fig(fig, "obj1_fig2_growth_phases", "Source: NPCI, UPI Product Statistics")
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.plot(m.Month, m["Volume (Mn)"], color=C[0], lw=1.8)
    for i, (name, mon, _) in enumerate(EVENTS):
        T = pd.Timestamp(mon); ax.axvline(T, color=C[(i + 1) % len(C)], ls="--", lw=1.2)
        ax.text(T, m["Volume (Mn)"].max() * (0.95 - 0.12 * i), " " + name.split(" (")[0], fontsize=7.5, color=INK2, va="top", bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=1))
    ax.set_title("Monthly UPI volume (Mn) and policy / technology interventions"); ax.set_ylabel("Transactions per month (Mn)")
    save_fig(fig, "obj1_fig3_interventions", "Source: NPCI, UPI Product Statistics")

    s = {"Volume FY2016-17 → FY2025-26": f"{v['2016-17']:.1f} Mn → {v['2025-26']:,.0f} Mn",
         "Value FY2016-17 → FY2025-26": f"₹{w['2016-17']:,.0f} cr → ₹{w['2025-26']:,.0f} cr",
         "Volume CAGR FY17 → FY26": f"{cagr.iloc[0, 4]:.1f}%",
         "Structural breaks (BIC)": f"{mb}: " + ", ".join(d.Month[k].strftime('%b %Y') for k in brk),
         "Significant interventions": ", ".join(it[it['Significant at 5%'] == 'Yes'].Intervention.str.split(' \\(').str[0])}
    return out, s


if __name__ == "__main__":
    o, s = run()
    for k in o: print(k); print(o[k].to_string(), "\n")
    for k, v in s.items(): print(k, ":", v)
