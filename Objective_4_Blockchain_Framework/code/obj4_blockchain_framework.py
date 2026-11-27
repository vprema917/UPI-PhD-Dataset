"""
OBJECTIVE 4 - AI + blockchain smart-contract framework for secure UPI e-commerce payments
(a layer on top of UPI, not a replacement for NPCI's system).

Part A - Prototype test. A permissioned (proof-of-authority) ledger with SHA-256 block hashes
and Merkle roots is implemented in Python. As its payload it records every official record
used in this study (NPCI monthly, ecosystem, bank, chargeback, MCC and state rows; Lok Sabha
fraud rows), as a regulator-observable audit trail. Tests: integrity check, tamper detection,
throughput on this computer.
Part B - Problem size from official data. NPCI chargeback (dispute) statistics and Lok Sabha
UPI-fraud data show how many disputes and how much fraud the escrow, merchant-registry and
evidence contracts would address. No effectiveness rate is assumed.
"""
import copy
import hashlib
import json
import time
import numpy as np
import pandas as pd
from scipy import stats
from common import DATA, load, save_fig, save_tab, plt, C, INK2


def sha(x): return hashlib.sha256(x.encode()).hexdigest()


def merkle(h):
    if not h: return sha("")
    while len(h) > 1:
        if len(h) % 2: h.append(h[-1])
        h = [sha(h[i] + h[i + 1]) for i in range(0, len(h), 2)]
    return h[0]


class Ledger:
    VALIDATORS = ["NPCI node", "Acquirer bank node", "Platform node"]

    def __init__(self): self.chain = [self._block(0, [], "0" * 64)]

    def _block(self, i, txs, prev):
        body = {"index": i, "validator": self.VALIDATORS[i % 3], "prev_hash": prev, "n_tx": len(txs),
                "merkle_root": merkle([sha(json.dumps(t, sort_keys=True)) for t in txs])}
        body["hash"] = sha(json.dumps(body, sort_keys=True)); body["txs"] = txs; return body

    def add(self, txs): self.chain.append(self._block(len(self.chain), txs, self.chain[-1]["hash"]))

    def verify(self):
        for i, b in enumerate(self.chain):
            body = {k: b[k] for k in ["index", "validator", "prev_hash", "n_tx", "merkle_root"]}
            if merkle([sha(json.dumps(t, sort_keys=True)) for t in b["txs"]]) != b["merkle_root"]: return False, i, "Merkle root mismatch (record altered)"
            if sha(json.dumps(body, sort_keys=True)) != b["hash"]: return False, i, "Block hash mismatch"
            if i and b["prev_hash"] != self.chain[i - 1]["hash"]: return False, i, "Broken link to previous block"
        return True, None, "Chain valid"


# ---------------- smart-contract rules (design, as in Kumari & Raj, IJEB 2026: SC = (P, C, A, T))
CONTRACTS = pd.DataFrame([
    ["Merchant registry", "Payee QR / VPA is a verified merchant", "Release to verified merchant; hold for KYC otherwise", "Fake merchant QR, impersonation"],
    ["AI fraud gate", "AI risk score below threshold", "Pay = 1; else hold for re-authentication (Pay = 0)", "Account takeover, phishing collect requests"],
    ["Escrow", "Delivery confirmed before deadline", "Release to merchant; automatic refund if not delivered", "Merchant non-delivery; refund disputes"],
    ["Dispute evidence", "Both parties' records on the ledger", "Chargeback decided from on-chain evidence", "Contested chargebacks (representments)"],
    ["Loyalty token", "Payment released", "Mint 1 point per ₹100", "Retention (not a fraud control)"],
], columns=["Contract", "Condition (C)", "Action (A)", "Risk addressed"])


def run():
    out = {"4a_contract_design": save_tab(CONTRACTS, "obj4_smart_contract_design")}
    # Part A - ledger of official records
    recs = []
    for f in sorted(DATA.glob("*.csv")):
        df = pd.read_csv(f)
        for r in df.astype(str).to_dict("records"): recs.append({"source": f.name, **r})
    led = Ledger(); t0 = time.perf_counter()
    for i in range(0, len(recs), 250): led.add(recs[i:i + 250])
    secs = time.perf_counter() - t0
    ok, _, msg = led.verify()
    tam = copy.deepcopy(led); blk = len(tam.chain) // 2; key = [k for k in tam.chain[blk]["txs"][5] if k != "source"][1]
    tam.chain[blk]["txs"][5][key] = "999999"; ok2, at, msg2 = tam.verify()
    tam2 = copy.deepcopy(led); tam2.chain[3]["prev_hash"] = "0" * 64; ok3, at3, msg3 = tam2.verify()
    ledger = pd.DataFrame([["Official records written to ledger", len(recs)], ["Source files", len(list(DATA.glob('*.csv')))],
                           ["Blocks (incl. genesis)", len(led.chain)], ["Records per block", 250],
                           ["Consensus", "Permissioned proof-of-authority, 3 validators, regulator read access"],
                           ["Time to build chain (s, this computer)", round(secs, 3)], ["Throughput (records/s)", round(len(recs) / secs)],
                           ["Integrity check", msg], [f"Tamper test 1: one value changed in block {blk}", f"{msg2} – detected at block {at}"],
                           ["Tamper test 2: block 3 link rewritten", f"{msg3} – detected at block {at3}"]], columns=["Item", "Result"])
    out["4b_ledger_test"] = save_tab(ledger, "obj4_ledger_integrity_test")
    pd.DataFrame([{k: v for k, v in b.items() if k != "txs"} for b in led.chain]).to_csv(DATA.parent / "outputs" / "tables" / "obj4_block_headers.csv", index=False)

    # Part B - problem size (official)
    cb = load("npci_chargebacks_monthly_2021_2026.csv", parse_dates=["Month"])
    cb["FY"] = cb.Month.apply(lambda d: f"{d.year}-{str(d.year + 1)[2:]}" if d.month >= 4 else f"{d.year - 1}-{str(d.year)[2:]}")
    y = cb[cb.FY == "2025-26"]
    f = load("loksabha_upi_frauds_FY2022_2026.csv")
    size = pd.DataFrame([
        ["Chargebacks (disputes) received, FY2025-26", f"{y['Chargebacks received'].sum():,.0f}", "NPCI chargeback statistics"],
        ["  of which contested by merchant bank (representments)", f"{y['Representments raised'].sum():,.0f} ({y['Representments raised'].sum() / y['Chargebacks received'].sum() * 100:.0f}%)", "NPCI"],
        ["  of which accepted (refunded)", f"{y['Chargebacks accepted'].sum():,.0f} ({y['Chargebacks accepted'].sum() / y['Chargebacks received'].sum() * 100:.0f}%)", "NPCI"],
        ["Average disputes per month, FY2025-26", f"{y['Chargebacks received'].mean():,.0f}", "NPCI"],
        ["UPI fraud incidents, Apr–Nov 2025", "10.64 lakh", "Lok Sabha USQ 2481"],
        ["UPI fraud amount, Apr–Nov 2025", "₹805 crore", "Lok Sabha USQ 2481"],
        ["UPI fraud amount, FY2021-22 to Nov 2025 (cumulative)", f"₹{f.amount_cr.sum():,.0f} crore", "Lok Sabha USQ 2481"]], columns=["Measure", "Value", "Source"])
    out["4c_problem_size"] = save_tab(size, "obj4_dispute_fraud_problem_size")
    r23 = cb[cb.FY == "2022-23"]["Chargebacks per lakh txns"].dropna(); r26 = cb[cb.FY == "2025-26"]["Chargebacks per lakh txns"].dropna()
    mw = stats.mannwhitneyu(r23, r26, alternative="greater")
    out["4d_dispute_rate_test"] = save_tab(pd.DataFrame([["Chargebacks per lakh txns, FY2022-23 vs FY2025-26", r23.mean(), r26.mean(), mw.statistic, mw.pvalue]],
                                                        columns=["Test", "Mean FY23", "Mean FY26", "U", "p-value"]).round(5), "obj4_dispute_rate_test")
    # H4: more than half of UPI disputes are contested by the merchant's bank (one-sample t-test on monthly shares)
    sh = (cb["Representments raised"] / cb["Chargebacks received"] * 100).dropna()
    tt = stats.ttest_1samp(sh, 50, alternative="greater")
    out["4e_contested_share_test"] = save_tab(pd.DataFrame([["Monthly share of disputes contested (representments), Mar 2021 – Mar 2026",
                                                            len(sh), sh.mean(), sh.std(), tt.statistic, tt.pvalue]],
                                                          columns=["Test", "Months", "Mean share %", "SD", "t", "p-value"]).round(5), "obj4_contested_share_test")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(cb.Month, cb["Chargebacks received"] / 1e5, width=25, color=C[0]); ax[0].set_title("UPI chargebacks received per month (lakh)")
    ax[1].bar(f.FY, f.amount_cr, color=C[1], width=0.6); ax[1].set_title("UPI fraud amount by FY (₹ crore; 2025-26 = Apr–Nov)")
    save_fig(fig, "obj4_fig1_disputes_frauds")
    s = {"Records on ledger / blocks": f"{len(recs):,} / {len(led.chain)}", "Throughput (this computer)": f"{len(recs)/secs:,.0f} records/s",
         "Tamper tests": f"both detected (blocks {at}, {at3})",
         "Disputes FY2025-26": f"{y['Chargebacks received'].sum()/1e5:.1f} lakh, {y['Representments raised'].sum()/y['Chargebacks received'].sum()*100:.0f}% contested",
         "Dispute rate FY23 → FY26": f"{r23.mean():.2f} → {r26.mean():.2f} per lakh (p {mw.pvalue:.4f})",
         "Share of disputes contested (monthly mean)": f"{sh.mean():.1f}% (t = {tt.statistic:.2f}, p {tt.pvalue:.4g})"}
    return out, s


if __name__ == "__main__":
    o, s = run()
    for k in o: print(o[k].to_string(), "\n")
    for k, v in s.items(): print(k, ":", v)
