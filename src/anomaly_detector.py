import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

CHANNEL_NORMS = {
    "ATM":150, "POS":85, "Online":250,
    "Mobile":60, "Contactless":35, "MOTO":180,
}
RISK_WEIGHTS = {
    "large_amount":    0.25,
    "late_night":      0.20,
    "international":   0.15,
    "reversal_mti":    0.20,
    "high_response":   0.10,
    "impossible_pin":  0.20,
    "contactless_high":0.20,
}
RISK_LABELS  = ["Low","Medium","High","Critical"]
RISK_COLORS  = {"Low":"#2ecc71","Medium":"#f39c12","High":"#e67e22","Critical":"#e74c3c"}


def detect_and_score(data, X_encoded, output_dir="outputs", plot_dir="outputs/plots"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    results = data.copy().reset_index(drop=True)

    # --- Isolation Forest ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)
    iso = IsolationForest(n_estimators=150, contamination=0.05, random_state=42)
    iso.fit(X_scaled)
    iso_pred   = iso.predict(X_scaled)           # -1=anomaly, 1=normal
    iso_scores = iso.score_samples(X_scaled)      # lower = more anomalous
    iso_norm   = 1 - (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min())

    results["iso_anomaly"] = (iso_pred == -1).astype(int)

    # --- Rule-based score ---
    norm_amount = results["channel"].map(CHANNEL_NORMS).fillna(100)
    s = np.zeros(len(results))
    s += np.where(results["amount"] > 3 * norm_amount,            RISK_WEIGHTS["large_amount"],    0)
    s += np.where(results["hour"].between(0,4) &
                  ~results["channel"].isin(["ATM","Online"]),      RISK_WEIGHTS["late_night"],      0)
    s += np.where(results["is_international"] == 1,                RISK_WEIGHTS["international"],   0)
    s += np.where(results["mti"].isin(["0400","0420"]),            RISK_WEIGHTS["reversal_mti"],    0)
    s += np.where(results["response_time_ms"] > 2000,              RISK_WEIGHTS["high_response"],   0)
    s += np.where((results["card_present"]==0) &
                  (results["pin_used"]==1),                        RISK_WEIGHTS["impossible_pin"],  0)
    s += np.where((results["contactless"]==1) &
                  (results["amount"] > 100),                       RISK_WEIGHTS["contactless_high"],0)
    rule_norm = np.clip(s, 0, 1.0)

    # --- Combined risk score 0–100 ---
    combined = (0.40 * iso_norm + 0.60 * rule_norm) * 100
    results["risk_score"] = np.round(combined, 2)
    results["risk_level"] = pd.cut(combined,
                                   bins=[0, 25, 50, 75, 100.001],
                                   labels=RISK_LABELS, right=False)

    # Save flagged CSV
    flagged = (results[results["risk_level"].isin(["High","Critical"])]
                       .sort_values("risk_score", ascending=False))
    flagged.to_csv(os.path.join(output_dir, "flagged_transactions.csv"), index=False)

    _print_summary(results, flagged)
    _plot_anomaly_by_channel(results, plot_dir)
    _plot_risk_distribution(results, plot_dir)
    _plot_risk_by_channel(results, plot_dir)
    _plot_risk_vs_amount(results, plot_dir)

    return results


def _print_summary(results, flagged):
    print("\n--- Anomaly & Risk Summary ---")
    print(f"Isolation Forest anomalies : {results['iso_anomaly'].sum():,}  "
          f"({results['iso_anomaly'].mean()*100:.1f}%)")
    print(f"High / Critical risk txns  : {len(flagged):,}  "
          f"({len(flagged)/len(results)*100:.1f}%)")
    vc = results["risk_level"].value_counts()
    for lv in RISK_LABELS:
        n = vc.get(lv, 0)
        print(f"  {lv:<10}: {n:>5,}  ({n/len(results)*100:.1f}%)")


def _plot_anomaly_by_channel(results, plot_dir):
    counts = (results.groupby(["channel","iso_anomaly"]).size()
                     .reset_index(name="count"))
    counts["label"] = counts["iso_anomaly"].map({0:"Normal",1:"Anomaly"})
    pivot = counts.pivot(index="channel", columns="label", values="count").fillna(0)
    
    order = [c for c in ["ATM","POS","Online","Mobile","Contactless","MOTO"]
             if c in pivot.index]
    pivot = pivot.reindex(order)
    
    fig, ax = plt.subplots(figsize=(9,5))
    pivot[["Normal","Anomaly"]].plot(kind="bar", ax=ax,
                                     color=["#3498db","#e74c3c"], width=0.6)
    ax.set_title("Normal vs Anomaly Transactions by Channel", fontsize=13)
    ax.set_xlabel("Channel"); ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir,"anomaly_by_channel.png"),
                dpi=100, bbox_inches="tight")
    plt.close()


def _plot_risk_distribution(results, plot_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5))
    ax1.hist(results["risk_score"], bins=40, color="steelblue", edgecolor="white")
    for x, label, color in [(25,"Low|Med","#f39c12"),(50,"Med|High","#e67e22"),(75,"High|Crit","#e74c3c")]:
        ax1.axvline(x, color=color, linestyle="--", linewidth=1.5, label=label)
    ax1.set_title("Risk Score Distribution"); ax1.set_xlabel("Risk Score (0–100)")
    ax1.legend(fontsize=8)

    vc = results["risk_level"].value_counts().reindex(RISK_LABELS)
    colors = [RISK_COLORS[lv] for lv in RISK_LABELS]
    bars = ax2.bar(RISK_LABELS, vc.values, color=colors)
    for bar, val in zip(bars, vc.values):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                 f"{val:,}", ha="center", fontsize=9)
    ax2.set_title("Transactions by Risk Level"); ax2.set_ylabel("Count")

    plt.suptitle("Risk Score Analysis", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir,"risk_score_distribution.png"),
                dpi=100, bbox_inches="tight")
    plt.close()


def _plot_risk_by_channel(results, plot_dir):
    order  = [c for c in ["ATM","POS","Online","Mobile","Contactless","MOTO"]
              if c in results["channel"].unique()]
    ct = (pd.crosstab(results["channel"], results["risk_level"])
            .reindex(order)
            .reindex(columns=RISK_LABELS, fill_value=0))
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

    ax = ct_pct.plot(kind="bar", stacked=True, figsize=(10,6),
                     color=[RISK_COLORS[l] for l in RISK_LABELS])
    ax.set_title("Risk Level Distribution by Channel (%)", fontsize=13)
    ax.set_xlabel("Channel"); ax.set_ylabel("% of Channel Transactions")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Risk Level", bbox_to_anchor=(1.01,1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir,"risk_by_channel.png"),
                dpi=100, bbox_inches="tight")
    plt.close()


def _plot_risk_vs_amount(results, plot_dir):
    plt.figure(figsize=(9,5))
    for lv in RISK_LABELS:
        sub = results[results["risk_level"]==lv]
        plt.scatter(sub["amount"], sub["risk_score"],
                    alpha=0.25, s=8, label=lv, color=RISK_COLORS[lv])
    plt.xlabel("Transaction Amount ($)")
    plt.ylabel("Risk Score (0–100)")
    plt.title("Risk Score vs Transaction Amount", fontsize=13)
    plt.legend(title="Risk Level", markerscale=3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir,"risk_vs_amount.png"),
                dpi=100, bbox_inches="tight")
    plt.close()
