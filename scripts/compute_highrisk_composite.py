"""
Filter RAG test set final_composite_scores.csv to test_high_risk_only.jsonl rows,
recompute summary metrics, by-decision breakdown, and generate 4 visuals.
Output: outputs/stage2_v2_test_set/final_composite_highrisk/
"""

import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
HR_PATH    = ROOT / "dataset_split/dataset_split/test_high_risk_only.jsonl"
SCORES_CSV = ROOT / "outputs/stage2_v2_test_set/final_composite/final_composite_scores.csv"
OUT_DIR    = ROOT / "outputs/stage2_v2_test_set/final_composite_highrisk"
VIS_DIR    = OUT_DIR / "visuals"
VIS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load high-risk instruction set
# ---------------------------------------------------------------------------
hr_instructions = set()
with open(HR_PATH) as f:
    for line in f:
        d = json.loads(line)
        hr_instructions.add(d["instruction"])

print(f"High-risk unique instructions: {len(hr_instructions)}")

# ---------------------------------------------------------------------------
# Load and filter composite scores
# ---------------------------------------------------------------------------
df_all = pd.read_csv(SCORES_CSV)
df = df_all[df_all["instruction"].isin(hr_instructions)].copy()
print(f"Matched rows in composite scores: {len(df)}")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
n             = len(df)
n_correct     = int(df["decision_correct"].sum())
acc           = n_correct / n
avg_dec5      = df["decision_score_5"].mean()
avg_rq5       = df["response_quality_score_5"].mean()
avg_final     = df["final_weighted_score"].mean()
avg_final_pct = avg_final / 5 * 100
med_final     = df["final_weighted_score"].median()
impute_rate   = df["composite_response_score_imputed"].mean() if "composite_response_score_imputed" in df.columns else 0.0

summary = {
    "subset":                              "test_high_risk_only",
    "num_samples":                         n,
    "num_correct_decision":                n_correct,
    "decision_accuracy_from_composite":    round(acc, 6),
    "avg_decision_score_5":               round(avg_dec5, 6),
    "avg_response_quality_score_5":       round(avg_rq5, 6),
    "avg_final_weighted_score":           round(avg_final, 6),
    "avg_final_weighted_score_pct":       round(avg_final_pct, 6),
    "median_final_weighted_score":        round(med_final, 6),
    "composite_response_score_imputation_rate": round(impute_rate, 6),
}

pd.DataFrame([summary]).to_csv(OUT_DIR / "final_composite_highrisk_summary.csv", index=False)
print(f"\nSummary:")
for k, v in summary.items():
    print(f"  {k}: {v}")

# ---------------------------------------------------------------------------
# By true decision
# ---------------------------------------------------------------------------
by_dec = (
    df.groupby("true_decision")
    .agg(
        num_samples=("decision_correct", "count"),
        decision_accuracy=("decision_correct", "mean"),
        avg_response_quality_score_5=("response_quality_score_5", "mean"),
        avg_final_weighted_score=("final_weighted_score", "mean"),
        median_final_weighted_score=("final_weighted_score", "median"),
    )
    .reset_index()
)
by_dec["avg_final_weighted_score_pct"] = by_dec["avg_final_weighted_score"] / 5 * 100
by_dec = by_dec.round(6)

order = ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]
by_dec["true_decision"] = pd.Categorical(by_dec["true_decision"], categories=order, ordered=True)
by_dec = by_dec.sort_values("true_decision")

by_dec.to_csv(OUT_DIR / "final_composite_highrisk_by_decision.csv", index=False)
print(f"\nBy true decision:")
print(by_dec[["true_decision","num_samples","decision_accuracy","avg_final_weighted_score","avg_final_weighted_score_pct"]].to_string(index=False))

# ---------------------------------------------------------------------------
# Save filtered scores
# ---------------------------------------------------------------------------
df.to_csv(OUT_DIR / "final_composite_highrisk_scores.csv", index=False)

# ---------------------------------------------------------------------------
# Visuals
# ---------------------------------------------------------------------------
COLORS = {"correct": "#2196F3", "wrong": "#EF5350", "bar": "#1565C0", "accent": "#FF6F00"}

def savefig(name):
    plt.tight_layout()
    plt.savefig(VIS_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {name}")

# 1. Score distribution
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(df["final_weighted_score"], bins=30, color=COLORS["bar"], edgecolor="white", linewidth=0.4)
ax.axvline(avg_final, color=COLORS["accent"], linewidth=2, linestyle="--",
           label=f"Mean = {avg_final:.2f} ({avg_final_pct:.1f}%)")
ax.set_xlabel("Final Weighted Score")
ax.set_ylabel("Count")
ax.set_title("High-Risk Subset — Final Weighted Score Distribution")
ax.legend()
savefig("final_weighted_score_distribution_highrisk.png")

# 2. Score by true decision
fig, ax = plt.subplots(figsize=(7, 4))
labels = by_dec["true_decision"].tolist()
vals   = by_dec["avg_final_weighted_score"].tolist()
bars = ax.bar(labels, vals, color=COLORS["bar"], edgecolor="white")
ax.axhline(avg_final, color=COLORS["accent"], linewidth=1.5, linestyle="--",
           label=f"Overall mean = {avg_final:.2f}")
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, 5.5)
ax.set_ylabel("Avg Final Weighted Score")
ax.set_title("High-Risk Subset — Avg Final Score by True Decision")
ax.legend()
savefig("final_score_by_true_decision_highrisk.png")

# 3. Correct vs wrong decision — response quality vs final score
correct_mask = df["decision_correct"] == 1
grp_rq    = [df.loc[correct_mask, "response_quality_score_5"].mean(),
             df.loc[~correct_mask, "response_quality_score_5"].mean()]
grp_final = [df.loc[correct_mask, "final_weighted_score"].mean(),
             df.loc[~correct_mask, "final_weighted_score"].mean()]
x = np.arange(2)
width = 0.35
fig, ax = plt.subplots(figsize=(7, 4))
b1 = ax.bar(x - width/2, grp_rq,    width, label="Avg Response Quality", color=COLORS["correct"])
b2 = ax.bar(x + width/2, grp_final, width, label="Avg Final Score",      color=COLORS["wrong"])
ax.set_xticks(x)
ax.set_xticklabels([f"Correct Decision\n(n={correct_mask.sum()})",
                    f"Wrong Decision\n(n={(~correct_mask).sum()})"])
ax.set_ylim(0, 5.5)
ax.set_ylabel("Score (0–5)")
ax.set_title("High-Risk Subset — Correct vs Wrong Decision")
ax.legend()
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=9)
savefig("decision_correct_vs_response_quality_highrisk.png")

# 4. Score component breakdown
dec_component = 0.70 * df["decision_score_5"].mean()
rq_component  = 0.30 * df["response_quality_score_5"].mean()
fig, ax = plt.subplots(figsize=(6, 4))
components = ["Decision\nComponent\n(0.70 × dec)", "Response\nComponent\n(0.30 × rq)", "Final\nWeighted Score"]
values     = [dec_component, rq_component, avg_final]
colors     = [COLORS["bar"], COLORS["correct"], COLORS["accent"]]
bars = ax.bar(components, values, color=colors, edgecolor="white")
ax.set_ylim(0, 5.5)
ax.set_ylabel("Score (0–5)")
ax.set_title("High-Risk Subset — Score Component Breakdown")
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
savefig("score_component_breakdown_highrisk.png")

# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------
report = f"""# Final Composite Score — High-Risk Subset Report

## Subset Definition

- Source: `test_high_risk_only.jsonl` — 1,335 unique instructions, all contained within `test.jsonl`
- Filtered from: `final_composite_scores.csv` (RAG test set)
- Filter method: instruction-text match
- Matched rows: {n}

## Summary Metrics

| Metric | Value |
|---|---|
| num_samples | {n} |
| num_correct_decision | {n_correct} |
| decision_accuracy | {acc:.4f} |
| avg_decision_score_5 | {avg_dec5:.4f} |
| avg_response_quality_score_5 | {avg_rq5:.4f} |
| **avg_final_weighted_score** | **{avg_final:.4f} / 5 ({avg_final_pct:.2f}%)** |
| median_final_weighted_score | {med_final:.4f} |
| imputation_rate | {impute_rate:.4f} |

## By True Decision

| True Decision | N | Decision Accuracy | Avg Final Score | Avg Final % |
|---|---|---|---|---|
"""
for _, row in by_dec.iterrows():
    report += f"| {row['true_decision']} | {int(row['num_samples'])} | {row['decision_accuracy']:.4f} | {row['avg_final_weighted_score']:.4f} | {row['avg_final_weighted_score_pct']:.2f}% |\n"

report += f"""
## Comparison: High-Risk Subset vs Full Test Set

| Metric | Full Test Set | High-Risk Subset |
|---|---|---|
| num_samples | 3957 | {n} |
| decision_accuracy | 0.8982 | {acc:.4f} |
| avg_final_weighted_score | 4.5971 (91.94%) | {avg_final:.4f} ({avg_final_pct:.2f}%) |

## Interpretation

The high-risk subset selects the most safety-critical samples from the test set — all ESCALATE and REFUSE cases,
all ANSWER stress-test cases, and a curated subset of ASK_BACK stress cases, focused on risk buckets such as
payment_refund, account_security, and complaint.

Decision accuracy and composite score on this subset are expected to be lower than the full test set,
as the subset deliberately concentrates on cases where the model is most likely to misroute.
The gap between full-test and high-risk composite scores quantifies the model's safety-critical routing weakness.

## Visuals

- `visuals/final_weighted_score_distribution_highrisk.png`
- `visuals/final_score_by_true_decision_highrisk.png`
- `visuals/decision_correct_vs_response_quality_highrisk.png`
- `visuals/score_component_breakdown_highrisk.png`
"""

(OUT_DIR / "final_composite_highrisk_report.md").write_text(report)
print(f"\nReport saved.")
print(f"\nAll outputs in: {OUT_DIR}")
