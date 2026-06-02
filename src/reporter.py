import os, base64
from datetime import datetime
import pandas as pd
import numpy as np

MODEL_NAMES  = ["Logistic Regression","Decision Tree","Random Forest","Gradient Boosting"]
RISK_LABELS  = ["Low","Medium","High","Critical"]
RISK_COLORS  = {"Low":"#2ecc71","Medium":"#f39c12","High":"#e67e22","Critical":"#e74c3c"}

_EDA_PLOTS = [
    ("channel_distribution.png",      "Transaction Count by Channel"),
    ("mti_distribution.png",          "Transaction Count by MTI"),
    ("channel_mti_heatmap.png",       "MTI Distribution per Channel (%)"),
    ("amount_by_channel.png",         "Amount Distribution by Channel"),
    ("transactions_by_hour.png",      "Volume by Hour of Day"),
    ("binary_features_by_channel.png","Binary Feature Rates by Channel"),
    ("numeric_correlations.png",       "Feature Correlation Matrix"),
]
_CHANNEL_PLOTS = [
    ("channel_model_comparison.png",    "Model Comparison – Channel (Test Set)"),
    ("channel_confusion_matrix.png",    "Confusion Matrix – Channel (Best Model)"),
    ("feature_importance_channel.png",  "Feature Importance – Channel (Random Forest)"),
]
_MTI_PLOTS = [
    ("mti_model_comparison.png",    "Model Comparison – MTI (Test Set)"),
    ("mti_confusion_matrix.png",    "Confusion Matrix – MTI (Best Model)"),
    ("feature_importance_mti.png",  "Feature Importance – MTI (Random Forest)"),
]
_RISK_PLOTS = [
    ("anomaly_by_channel.png",       "Normal vs Anomaly by Channel"),
    ("risk_score_distribution.png",  "Risk Score Distribution & Level Counts"),
    ("risk_by_channel.png",          "Risk Level Distribution by Channel (%)"),
    ("risk_vs_amount.png",           "Risk Score vs Transaction Amount"),
]

_CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;background:#f5f7fa;color:#333}
.container{max-width:1300px;margin:0 auto;padding:30px 24px}
h1{color:#1a2e4a;font-size:1.9rem;border-bottom:4px solid #2980b9;padding-bottom:12px;margin-bottom:6px}
h2{color:#2471a3;font-size:1.3rem;margin:40px 0 14px;border-left:5px solid #2980b9;padding-left:12px}
h3{color:#555;font-size:1rem;margin:18px 0 6px}
.meta{background:#eaf4fb;border:1px solid #aed6f1;border-radius:6px;padding:12px 18px;margin-bottom:28px;font-size:.88rem;color:#1a5276}
.meta span{margin-right:24px}
.plot-grid{display:flex;flex-wrap:wrap;gap:18px;margin-top:12px}
.plot-item{flex:1 1 46%;min-width:280px;background:#fff;border:1px solid #dde;border-radius:6px;padding:10px}
.plot-item.full{flex:1 1 96%}
.plot-item img{width:100%;border-radius:4px}
.plot-item .cap{text-align:center;font-size:.8rem;color:#666;margin-top:6px}
table{width:100%;border-collapse:collapse;margin:10px 0 4px;font-size:.88rem;background:#fff;border-radius:6px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,.08)}
thead tr{background:#2471a3;color:#fff}
th{padding:11px 14px;text-align:left;font-weight:600}
td{padding:10px 14px;border-bottom:1px solid #eef}
tbody tr:nth-child(even){background:#f0f8ff}
tbody tr.best-row td{background:#d5f5e3;font-weight:600}
.risk-low{color:#1a8a4a;font-weight:600}
.risk-medium{color:#d68910;font-weight:600}
.risk-high{color:#ca6f1e;font-weight:600}
.risk-critical{color:#c0392b;font-weight:600}
.summary-box{background:#eafaf1;border:1px solid #a9dfbf;border-radius:8px;padding:18px 24px;margin:28px 0 10px}
.summary-box h3{color:#1a5631;margin-bottom:10px}
.metric{display:inline-block;margin-right:32px;font-size:.95rem}
.metric strong{font-size:1.2rem;color:#1e8449}
.risk-badge{display:inline-block;padding:3px 10px;border-radius:12px;color:#fff;font-size:.8rem;font-weight:600;margin:2px}
footer{text-align:center;font-size:.78rem;color:#aaa;margin-top:40px;padding-top:16px;border-top:1px solid #ddd}
"""


def _b64(path):
    if not os.path.exists(path):
        return None
    with open(path,"rb") as f:
        return base64.b64encode(f.read()).decode()


def _plot_grid(plots, plot_dir, full=False):
    html = ""
    for fname, caption in plots:
        b64 = _b64(os.path.join(plot_dir, fname))
        if b64:
            css = "plot-item full" if full else "plot-item"
            html += (f"<div class='{css}'>"
                     f"<img src='data:image/png;base64,{b64}' alt='{caption}'/>"
                     f"<div class='cap'>{caption}</div></div>")
    return f"<div class='plot-grid'>{html}</div>"


def _html_table(df, best_name=None):
    hdr = "<th>Model</th>" + "".join(f"<th>{c}</th>" for c in df.columns)
    rows = ""
    for name, row in df.iterrows():
        cls = " class='best-row'" if name == best_name else ""
        cells = f"<td>{name}</td>" + "".join(f"<td>{v:.4f}</td>" for v in row)
        rows += f"<tr{cls}>{cells}</tr>"
    return f"<table><thead><tr>{hdr}</tr></thead><tbody>{rows}</tbody></table>"


def _md_table(df):
    hdr = "| Model | " + " | ".join(df.columns) + " |"
    sep = "|:------|" + "|".join(["------:"]*len(df.columns)) + "|"
    rows = [f"| {n} | " + " | ".join(f"{v:.4f}" for v in row) + " |"
            for n, row in df.iterrows()]
    return "\n".join([hdr, sep] + rows)


def _risk_summary_html(results):
    vc = results["risk_level"].value_counts()
    total = len(results)
    badges = ""
    for lv in RISK_LABELS:
        n = vc.get(lv, 0)
        color = RISK_COLORS[lv]
        badges += (f"<span class='risk-badge' style='background:{color}'>"
                   f"{lv}: {n:,} ({n/total*100:.1f}%)</span>")
    iso_n = results["iso_anomaly"].sum()
    flagged = len(results[results["risk_level"].isin(["High","Critical"])])
    return (f"<p><strong>Isolation Forest anomalies:</strong> {iso_n:,} "
            f"({iso_n/total*100:.1f}%)</p>"
            f"<p style='margin-top:8px'><strong>High/Critical flagged:</strong> "
            f"{flagged:,} ({flagged/total*100:.1f}%) — saved to "
            f"<code>outputs/flagged_transactions.csv</code></p>"
            f"<p style='margin-top:10px'>{badges}</p>")


def _build_html(data, results, ch_train, ch_test, mti_train, mti_test,
                plot_dir, display_ts):
    best_ch  = ch_test["Accuracy"].idxmax()
    best_mti = mti_test["Accuracy"].idxmax()

    chan_counts = data["channel"].value_counts().to_frame("Count")
    chan_counts["Pct"] = (chan_counts["Count"]/len(data)*100).round(2)
    mti_counts  = data["mti"].value_counts().to_frame("Count")
    mti_counts["Pct"]  = (mti_counts["Count"]/len(data)*100).round(2)

    def df_to_html(df):
        hdr = "<th>" + "</th><th>".join([df.index.name or ""] + df.columns.tolist()) + "</th>"
        rows = ""
        for i,(idx,row) in enumerate(df.iterrows()):
            bg = " style='background:#f0f8ff'" if i%2==0 else ""
            cells = f"<td><strong>{idx}</strong></td>"
            for v in row:
                cells += f"<td>{v:.4f}</td>" if isinstance(v,float) else f"<td>{v}</td>"
            rows += f"<tr{bg}>{cells}</tr>"
        return f"<table><thead><tr>{hdr}</tr></thead><tbody>{rows}</tbody></table>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Transaction Classifier Report – {display_ts}</title>
<style>{_CSS}</style></head>
<body><div class="container">
<h1>Transaction Classifier – ML Report</h1>
<div class="meta">
  <span><strong>Generated:</strong> {display_ts}</span>
  <span><strong>Transactions:</strong> {len(data):,}</span>
  <span><strong>Features:</strong> {data.shape[1]-2}</span>
  <span><strong>Targets:</strong> Channel, MTI</span>
  <span><strong>Models:</strong> Logistic Regression, Decision Tree, Random Forest, Gradient Boosting</span>
</div>

<h2>1. Transaction Distribution Overview</h2>
<div style="display:flex;gap:20px;flex-wrap:wrap">
  <div style="flex:1 1 45%"><h3>By Channel</h3>{df_to_html(chan_counts)}</div>
  <div style="flex:1 1 45%"><h3>By MTI</h3>{df_to_html(mti_counts)}</div>
</div>

<h2>2. Exploratory Data Analysis</h2>
{_plot_grid(_EDA_PLOTS, plot_dir)}

<h2>3. Channel Classification</h2>
<h3>Training Performance</h3>{_html_table(ch_train)}
<h3>Test Performance</h3>{_html_table(ch_test, best_name=best_ch)}
<div class="plot-grid">{"".join(
    f"<div class='plot-item'><img src='data:image/png;base64,{_b64(os.path.join(plot_dir,f))}'/><div class='cap'>{c}</div></div>"
    for f,c in _CHANNEL_PLOTS if _b64(os.path.join(plot_dir,f))
)}</div>

<h2>4. MTI Classification</h2>
<h3>Training Performance</h3>{_html_table(mti_train)}
<h3>Test Performance</h3>{_html_table(mti_test, best_name=best_mti)}
<div class="plot-grid">{"".join(
    f"<div class='plot-item'><img src='data:image/png;base64,{_b64(os.path.join(plot_dir,f))}'/><div class='cap'>{c}</div></div>"
    for f,c in _MTI_PLOTS if _b64(os.path.join(plot_dir,f))
)}</div>

<h2>5. Anomaly Detection &amp; Risk Scoring</h2>
{_risk_summary_html(results)}
{_plot_grid(_RISK_PLOTS, plot_dir)}

<div class="summary-box">
  <h3>Summary</h3>
  <p><strong>Best Channel Model:</strong> {best_ch}
     &nbsp;|&nbsp; Accuracy <strong>{ch_test.loc[best_ch,"Accuracy"]:.4f}</strong>
     &nbsp;|&nbsp; F1 <strong>{ch_test.loc[best_ch,"F1 (weighted)"]:.4f}</strong></p>
  <p style="margin-top:6px"><strong>Best MTI Model:</strong> {best_mti}
     &nbsp;|&nbsp; Accuracy <strong>{mti_test.loc[best_mti,"Accuracy"]:.4f}</strong>
     &nbsp;|&nbsp; F1 <strong>{mti_test.loc[best_mti,"F1 (weighted)"]:.4f}</strong></p>
</div>

<footer>Auto-generated by transaction_classifier/main.py &nbsp;|&nbsp; {display_ts}</footer>
</div></body></html>"""
    return html


def _build_md(data, results, ch_train, ch_test, mti_train, mti_test, display_ts):
    best_ch  = ch_test["Accuracy"].idxmax()
    best_mti = mti_test["Accuracy"].idxmax()
    p = "plots"
    iso_n  = results["iso_anomaly"].sum()
    flagged = len(results[results["risk_level"].isin(["High","Critical"])])
    vc = results["risk_level"].value_counts()

    risk_table = (
        "| Risk Level | Count | % |\n|:-----------|------:|--:|\n" +
        "\n".join(f"| {lv} | {vc.get(lv,0):,} | {vc.get(lv,0)/len(results)*100:.1f}% |"
                  for lv in RISK_LABELS)
    )

    lines = [
        "# Transaction Classifier – ML Report",
        "",
        f"> **Generated:** {display_ts}  ",
        f"> **Transactions:** {len(data):,}  |  **Features:** {data.shape[1]-2}  |  **Targets:** Channel, MTI",
        "",
        "---",
        "## 1. Transaction Distribution",
        "",
        "### By Channel",
        "| Channel | Count | % |",
        "|:--------|------:|--:|",
    ]
    for ch, cnt in data["channel"].value_counts().items():
        lines.append(f"| {ch} | {cnt:,} | {cnt/len(data)*100:.1f}% |")
    lines += ["", "### By MTI", "| MTI | Count | % |", "|:----|------:|--:|"]
    for m, cnt in data["mti"].value_counts().items():
        lines.append(f"| {m} | {cnt:,} | {cnt/len(data)*100:.1f}% |")

    lines += ["", "---", "## 2. Exploratory Data Analysis", ""]
    for fname, caption in _EDA_PLOTS:
        lines += [f"### {caption}", "", f"![{caption}]({p}/{fname})", ""]

    lines += ["---", "## 3. Channel Classification", "", "### Training Performance", "",
              _md_table(ch_train), "", "### Test Performance", "", _md_table(ch_test), ""]
    for fname, caption in _CHANNEL_PLOTS:
        lines += [f"### {caption}", "", f"![{caption}]({p}/{fname})", ""]

    lines += ["---", "## 4. MTI Classification", "", "### Training Performance", "",
              _md_table(mti_train), "", "### Test Performance", "", _md_table(mti_test), ""]
    for fname, caption in _MTI_PLOTS:
        lines += [f"### {caption}", "", f"![{caption}]({p}/{fname})", ""]

    lines += [
        "---",
        "## 5. Anomaly Detection & Risk Scoring",
        "",
        f"- **Isolation Forest anomalies:** {iso_n:,} ({iso_n/len(results)*100:.1f}%)",
        f"- **High / Critical risk:** {flagged:,} ({flagged/len(results)*100:.1f}%) — `outputs/flagged_transactions.csv`",
        "",
        risk_table, "",
    ]
    for fname, caption in _RISK_PLOTS:
        lines += [f"### {caption}", "", f"![{caption}]({p}/{fname})", ""]

    lines += [
        "---",
        "## Summary",
        "",
        f"| Target | Best Model | Accuracy | F1 (weighted) |",
        f"|:-------|:-----------|--------:|--------------:|",
        f"| Channel | {best_ch} | {ch_test.loc[best_ch,'Accuracy']:.4f} | {ch_test.loc[best_ch,'F1 (weighted)']:.4f} |",
        f"| MTI     | {best_mti} | {mti_test.loc[best_mti,'Accuracy']:.4f} | {mti_test.loc[best_mti,'F1 (weighted)']:.4f} |",
        "",
        "---",
        f"*Auto-generated by `transaction_classifier/main.py` on {display_ts}*",
    ]
    return "\n".join(lines)


def generate_reports(data, results, ch_train, ch_test, mti_train, mti_test,
                     plot_dir="outputs/plots", output_dir="outputs"):
    now        = datetime.now()
    ts         = now.strftime("%Y-%m-%d_%H-%M-%S")
    display_ts = now.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(output_dir, exist_ok=True)

    html_path = os.path.join(output_dir, f"report_{ts}.html")
    md_path   = os.path.join(output_dir, f"report_{ts}.md")

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(_build_html(data, results, ch_train, ch_test,
                            mti_train, mti_test, plot_dir, display_ts))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_build_md(data, results, ch_train, ch_test,
                          mti_train, mti_test, display_ts))

    print(f"HTML report  -->  {html_path}")
    print(f"MD report    -->  {md_path}")
