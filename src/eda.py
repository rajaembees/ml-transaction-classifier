import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

CHANNEL_ORDER = ["ATM", "POS", "Online", "Mobile", "Contactless", "MOTO"]
MTI_ORDER     = ["0100", "0200", "0400", "0420", "0800"]
MTI_LABELS    = {"0100":"Auth Request","0200":"Purchase","0400":"Reversal",
                 "0420":"Rev. Advice","0800":"Network Mgmt"}
PALETTE       = "Set2"


def run_eda(data, output_dir="outputs/plots"):
    os.makedirs(output_dir, exist_ok=True)
    _channel_dist(data, output_dir)
    _mti_dist(data, output_dir)
    _channel_mti_heatmap(data, output_dir)
    _amount_by_channel(data, output_dir)
    _txn_by_hour(data, output_dir)
    _binary_by_channel(data, output_dir)
    _numeric_corr(data, output_dir)
    print(f"EDA plots saved to {output_dir}/")


def _channel_dist(data, d):
    counts = data["channel"].value_counts().reindex(CHANNEL_ORDER).dropna()
    pcts   = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(9,5))
    bars = ax.bar(counts.index, counts.values,
                  color=sns.color_palette(PALETTE, len(counts)))
    for bar, pct in zip(bars, pcts):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+8,
                f"{pct:.1f}%", ha="center", fontsize=9)
    ax.set_title("Transaction Count by Channel", fontsize=13)
    ax.set_xlabel("Channel"); ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(d,"channel_distribution.png"), dpi=100, bbox_inches="tight")
    plt.close()


def _mti_dist(data, d):
    counts = data["mti"].value_counts().reindex(MTI_ORDER).dropna()
    labels = [f"{m}\n{MTI_LABELS[m]}" for m in counts.index]
    fig, ax = plt.subplots(figsize=(9,5))
    bars = ax.bar(labels, counts.values,
                  color=sns.color_palette("Set1", len(counts)))
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+8,
                f"{val:,}", ha="center", fontsize=9)
    ax.set_title("Transaction Count by MTI (Message Type Indicator)", fontsize=13)
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(d,"mti_distribution.png"), dpi=100, bbox_inches="tight")
    plt.close()


def _channel_mti_heatmap(data, d):
    ct = pd.crosstab(data["channel"], data["mti"])
    ct = ct.reindex(CHANNEL_ORDER).reindex(columns=MTI_ORDER).fillna(0)
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    plt.figure(figsize=(9,6))
    sns.heatmap(ct_pct, annot=True, fmt=".1f", cmap="YlOrRd",
                linewidths=0.5, cbar_kws={"label":"% of Channel Row"})
    plt.title("MTI Distribution per Channel (%)", fontsize=13)
    plt.ylabel("Channel"); plt.xlabel("MTI")
    plt.tight_layout()
    plt.savefig(os.path.join(d,"channel_mti_heatmap.png"), dpi=100, bbox_inches="tight")
    plt.close()


def _amount_by_channel(data, d):
    order = [c for c in CHANNEL_ORDER if c in data["channel"].unique()]
    plt.figure(figsize=(10,5))
    sns.boxplot(data=data, x="channel", y="amount", order=order,
                palette=PALETTE, flierprops=dict(marker=".", markersize=3))
    plt.title("Transaction Amount by Channel", fontsize=13)
    plt.xlabel("Channel"); plt.ylabel("Amount ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(d,"amount_by_channel.png"), dpi=100, bbox_inches="tight")
    plt.close()


def _txn_by_hour(data, d):
    hourly = (data.groupby(["hour","channel"]).size()
                  .reset_index(name="count")
                  .pivot(index="hour", columns="channel", values="count")
                  .fillna(0))
    colors = sns.color_palette(PALETTE, len(CHANNEL_ORDER))
    plt.figure(figsize=(13,5))
    for i, ch in enumerate([c for c in CHANNEL_ORDER if c in hourly.columns]):
        plt.plot(hourly.index, hourly[ch], marker="o", markersize=3,
                 label=ch, color=colors[i], linewidth=1.8)
    plt.title("Transaction Volume by Hour of Day", fontsize=13)
    plt.xlabel("Hour"); plt.ylabel("Count")
    plt.xticks(range(0,24)); plt.grid(alpha=0.3); plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(d,"transactions_by_hour.png"), dpi=100, bbox_inches="tight")
    plt.close()


def _binary_by_channel(data, d):
    cols  = ["card_present","pin_used","contactless","cvv_verified","is_international"]
    means = data.groupby("channel")[cols].mean().reindex(CHANNEL_ORDER) * 100
    fig, axes = plt.subplots(1, len(cols), figsize=(15,5))
    colors = sns.color_palette(PALETTE, len(CHANNEL_ORDER))
    for i, col in enumerate(cols):
        axes[i].bar(means.index, means[col], color=colors)
        axes[i].set_title(col.replace("_","\n"), fontsize=8)
        axes[i].set_ylim(0, 115)
        axes[i].tick_params(axis="x", rotation=45, labelsize=7)
        if i == 0: axes[i].set_ylabel("% True")
        for j, v in enumerate(means[col]):
            axes[i].text(j, v+1, f"{v:.0f}%", ha="center", fontsize=7)
    plt.suptitle("Binary Feature Rates by Channel", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(d,"binary_features_by_channel.png"), dpi=100, bbox_inches="tight")
    plt.close()


def _numeric_corr(data, d):
    cols = ["amount","hour","day_of_week","response_time_ms",
            "is_international","card_present","pin_used","contactless","cvv_verified"]
    plt.figure(figsize=(9,7))
    sns.heatmap(data[cols].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", linewidths=0.5)
    plt.title("Feature Correlation Matrix", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(d,"numeric_correlations.png"), dpi=100, bbox_inches="tight")
    plt.close()
