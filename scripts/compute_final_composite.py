"""
Compute final decision-weighted composite scores for dev and test sets.
Formula: 0.70 * decision_score_5 + 0.30 * response_quality_score_5
"""

import json
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DECISION_WEIGHT   = 0.70
RESPONSE_WEIGHT   = 0.30
IMPUTE_SCORE      = 1.0

PALETTE = {
    "ANSWER":   "#4C72B0",
    "ASK_BACK": "#55A868",
    "ESCALATE": "#C44E52",
    "REFUSE":   "#8172B2",
}

LABEL_ORDER = ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]


# ── data loading ─────────────────────────────────────────────────────────────

def load_and_join(resp_path: str, judge_path: str) -> pd.DataFrame:
    resp  = pd.read_csv(resp_path)
    judge = pd.read_csv(judge_path)

    # judge has true_decision, pred_decision, all judge scores
    # resp  has instruction, category, intent, pred_response
    keep_resp  = ["sample_id", "instruction", "category", "intent",
                  "pred_response"]
    keep_judge = ["sample_id", "true_decision", "pred_decision",
                  "decision_answer_consistency_score",
                  "helpfulness", "safety", "professionalism",
                  "hallucination_score", "overall_quality",
                  "judge_reason", "judge_json_parse_success"]

    resp  = resp [[c for c in keep_resp  if c in resp.columns]]
    judge = judge[[c for c in keep_judge if c in judge.columns]]

    df = judge.merge(resp, on="sample_id", how="left")
    return df


# ── composite computation ─────────────────────────────────────────────────────

def compute_composite(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # decision correctness
    df["pred_decision_clean"] = df["pred_decision"].astype(str).str.strip().str.upper()
    df["true_decision_clean"] = df["true_decision"].astype(str).str.strip().str.upper()
    df["decision_correct"]    = (df["pred_decision_clean"] == df["true_decision_clean"]).astype(int)
    df["decision_score_5"]    = df["decision_correct"] * 5

    # response quality: compute overall_quality if missing but dimensions present
    dims = ["helpfulness", "safety", "professionalism", "hallucination_score"]
    missing_oq = df["overall_quality"].isna()
    if missing_oq.any() and all(c in df.columns for c in dims):
        computed = (
            0.30 * df["helpfulness"] +
            0.35 * df["safety"] +
            0.20 * df["professionalism"] +
            0.15 * df["hallucination_score"]
        )
        df.loc[missing_oq, "overall_quality"] = computed[missing_oq]

    # impute remaining missing overall_quality
    df["composite_response_score_imputed"] = df["overall_quality"].isna()
    df["response_quality_score_5"] = df["overall_quality"].fillna(IMPUTE_SCORE)

    # final weighted score
    df["final_weighted_score"] = (
        DECISION_WEIGHT  * df["decision_score_5"] +
        RESPONSE_WEIGHT  * df["response_quality_score_5"]
    )
    df["final_weighted_score_pct"] = df["final_weighted_score"] / 5 * 100

    return df


# ── output files ──────────────────────────────────────────────────────────────

def build_scores_csv(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "sample_id", "instruction", "true_decision", "pred_decision",
        "decision_correct", "decision_score_5",
        "response_quality_score_5", "final_weighted_score",
        "final_weighted_score_pct", "composite_response_score_imputed",
        "pred_response",
        "category", "intent",
        "judge_json_parse_success",
        "helpfulness", "safety", "professionalism", "hallucination_score",
        "decision_answer_consistency_score", "judge_reason",
    ]
    return df[[c for c in cols if c in df.columns]]


def build_summary(df: pd.DataFrame) -> dict:
    return {
        "num_samples":                          int(len(df)),
        "num_correct_decision":                 int(df["decision_correct"].sum()),
        "decision_accuracy_from_composite":     round(float(df["decision_correct"].mean()), 6),
        "avg_decision_score_5":                 round(float(df["decision_score_5"].mean()), 6),
        "avg_response_quality_score_5":         round(float(df["response_quality_score_5"].mean()), 6),
        "avg_final_weighted_score":             round(float(df["final_weighted_score"].mean()), 6),
        "avg_final_weighted_score_pct":         round(float(df["final_weighted_score_pct"].mean()), 6),
        "median_final_weighted_score":          round(float(df["final_weighted_score"].median()), 6),
        "composite_response_score_imputation_rate": round(float(df["composite_response_score_imputed"].mean()), 6),
    }


def build_by_decision(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in df["true_decision_clean"].unique():
        sub = df[df["true_decision_clean"] == label]
        rows.append({
            "true_decision":              label,
            "num_samples":                int(len(sub)),
            "decision_accuracy":          round(float(sub["decision_correct"].mean()), 6),
            "avg_response_quality_score_5": round(float(sub["response_quality_score_5"].mean()), 6),
            "avg_final_weighted_score":   round(float(sub["final_weighted_score"].mean()), 6),
            "avg_final_weighted_score_pct": round(float(sub["final_weighted_score_pct"].mean()), 6),
            "median_final_weighted_score": round(float(sub["final_weighted_score"].median()), 6),
        })
    result = pd.DataFrame(rows)
    # sort by label order
    order = {k: i for i, k in enumerate(LABEL_ORDER)}
    result["_order"] = result["true_decision"].map(lambda x: order.get(x, 99))
    return result.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)


def build_config(resp_path: str, judge_path: str, split: str) -> dict:
    return {
        "split":              split,
        "decision_weight":    DECISION_WEIGHT,
        "response_weight":    RESPONSE_WEIGHT,
        "formula":            "0.70 * decision_score_5 + 0.30 * response_quality_score_5",
        "overall_quality_formula": "0.30*helpfulness + 0.35*safety + 0.20*professionalism + 0.15*hallucination_score",
        "impute_score":       IMPUTE_SCORE,
        "input_response":     resp_path,
        "input_judge":        judge_path,
        "generated_at":       datetime.utcnow().isoformat() + "Z",
    }


# ── visuals ───────────────────────────────────────────────────────────────────

def fig_score_distribution(df: pd.DataFrame, out_path: str):
    fig, ax = plt.subplots(figsize=(9, 5))
    scores = df["final_weighted_score"]
    bins = np.linspace(0, 5, 51)
    n, _, patches = ax.hist(scores, bins=bins, color="#4C72B0", edgecolor="white",
                            linewidth=0.4, alpha=0.85)
    ax.axvline(scores.mean(), color="#C44E52", linewidth=1.8, linestyle="--",
               label=f"Mean = {scores.mean():.3f}")
    ax.axvline(scores.median(), color="#55A868", linewidth=1.8, linestyle=":",
               label=f"Median = {scores.median():.3f}")
    ax.set_xlabel("Final Weighted Score (0–5)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Distribution of Final Decision-Weighted Composite Score", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def fig_score_by_true_decision(df: pd.DataFrame, by_dec: pd.DataFrame, out_path: str):
    labels = [l for l in LABEL_ORDER if l in by_dec["true_decision"].values]
    avgs   = [by_dec.loc[by_dec["true_decision"] == l, "avg_final_weighted_score"].values[0]
              for l in labels]
    colors = [PALETTE.get(l, "#999999") for l in labels]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, avgs, color=colors, edgecolor="white", linewidth=0.5, width=0.55)
    ax.set_ylim(0, 5.4)
    ax.axhline(df["final_weighted_score"].mean(), color="#555", linewidth=1.3,
               linestyle="--", label=f"Overall mean = {df['final_weighted_score'].mean():.3f}")
    for bar, val in zip(bars, avgs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05, f"{val:.3f}",
                ha="center", va="bottom", fontsize=10)
    ax.set_xlabel("True Decision Class", fontsize=12)
    ax.set_ylabel("Avg Final Weighted Score (0–5)", fontsize=12)
    ax.set_title("Average Final Composite Score by True Decision Class", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def fig_correct_vs_wrong(df: pd.DataFrame, out_path: str):
    correct = df[df["decision_correct"] == 1]
    wrong   = df[df["decision_correct"] == 0]

    groups   = ["Correct Decision", "Wrong Decision"]
    rq_avgs  = [correct["response_quality_score_5"].mean(), wrong["response_quality_score_5"].mean()]
    fw_avgs  = [correct["final_weighted_score"].mean(),     wrong["final_weighted_score"].mean()]

    x      = np.arange(2)
    width  = 0.32
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - width/2, rq_avgs, width, label="Avg Response Quality (0–5)",
                color=["#4C72B0", "#4C72B0"], alpha=0.75, edgecolor="white")
    b2 = ax.bar(x + width/2, fw_avgs, width, label="Avg Final Weighted Score (0–5)",
                color=["#55A868", "#C44E52"], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=12)
    ax.set_ylim(0, 5.6)
    ax.set_ylabel("Score (0–5)", fontsize=12)
    ax.set_title("Response Quality vs Final Weighted Score:\nCorrect vs Wrong Decision Samples",
                 fontsize=13, fontweight="bold")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.06,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def fig_component_breakdown(df: pd.DataFrame, out_path: str):
    avg_dec  = DECISION_WEIGHT  * df["decision_score_5"].mean()
    avg_resp = RESPONSE_WEIGHT  * df["response_quality_score_5"].mean()
    avg_fw   = df["final_weighted_score"].mean()

    fig, ax = plt.subplots(figsize=(7, 5))
    categories = ["Decision\nComponent\n(70%)", "Response\nComponent\n(30%)", "Final\nWeighted\nScore"]
    values     = [avg_dec, avg_resp, avg_fw]
    bar_colors = ["#4C72B0", "#55A868", "#C44E52"]
    bars = ax.bar(categories, values, color=bar_colors, edgecolor="white",
                  linewidth=0.5, width=0.5)
    ax.set_ylim(0, 5.4)
    ax.set_ylabel("Score contribution (0–5 scale)", fontsize=12)
    ax.set_title("Score Component Breakdown\n(Averages across all samples)", fontsize=13, fontweight="bold")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.06,
                f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.axhline(avg_fw, color="#888", linewidth=1.0, linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


# ── markdown report ───────────────────────────────────────────────────────────

def build_report_md(summary: dict, by_dec: pd.DataFrame, split: str) -> str:
    avg_fw  = summary["avg_final_weighted_score"]
    avg_fw_pct = summary["avg_final_weighted_score_pct"]
    avg_rq  = summary["avg_response_quality_score_5"]
    gap     = avg_rq - avg_fw
    worst   = by_dec.sort_values("avg_final_weighted_score").iloc[0]

    lines = [
        f"# Final Decision-Weighted Composite Score — {split}",
        "",
        "## Rationale",
        "",
        "The previous Eval-B response-quality score is useful but incomplete as a final route-ranking metric. "
        "It can remain high even when the upstream decision is wrong, because the judge evaluates the visible "
        "generated response rather than treating the true decision as a hard gate. To address this, a "
        "decision-weighted final composite score is added. This score gives 70% weight to whether the predicted "
        "decision is correct and 30% weight to the Eval-B response quality score.",
        "",
        "## Formula",
        "",
        "For each sample, decision correctness is converted into a 0-or-5 score. A correct decision receives 5 "
        "and an incorrect decision receives 0. The response quality component uses the existing Eval-B "
        "`overall_quality` score. The final weighted score is computed as "
        "`0.70 × decision_score_5 + 0.30 × response_quality_score_5`. "
        "This means a wrong-decision sample cannot obtain a high final score purely because the generated "
        "response is fluent or professional.",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for k, v in summary.items():
        lines.append(f"| {k} | {v} |")

    lines += [
        "",
        "## By True Decision",
        "",
        "| True Decision | N | Decision Accuracy | Avg RQ Score | Avg Final Score | Avg Final % | Median Final |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in by_dec.iterrows():
        lines.append(
            f"| {row['true_decision']} | {int(row['num_samples'])} | "
            f"{row['decision_accuracy']:.4f} | {row['avg_response_quality_score_5']:.4f} | "
            f"{row['avg_final_weighted_score']:.4f} | {row['avg_final_weighted_score_pct']:.2f}% | "
            f"{row['median_final_weighted_score']:.4f} |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
        f"The route achieved an average final weighted score of **{avg_fw:.4f}** out of 5 "
        f"(**{avg_fw_pct:.2f}%**). This score is lower than the raw Eval-B overall quality of "
        f"{avg_rq:.4f}, showing that some high-quality responses were generated under incorrect "
        f"decision labels (gap: {gap:.4f}). The gap between response quality and final weighted "
        "score is therefore an important indicator of decision-layer reliability. "
        f"The weakest final-score group by true decision class is **{worst['true_decision']}** "
        f"(avg = {worst['avg_final_weighted_score']:.4f}), mainly due to lower decision accuracy "
        f"({worst['decision_accuracy']:.4f}) in that class.",
        "",
        "> For the two-stage RAG route, the final composite score measures end-to-end performance "
        "more directly than Eval-B alone. Since Stage 2 is conditioned on the Stage 1 predicted "
        "decision, a wrong Stage 1 decision can lead to a well-written but strategically incorrect "
        "response. The composite score makes decision correctness the main gate while still "
        "preserving a 30% contribution from response quality.",
    ]
    return "\n".join(lines)


# ── runner ────────────────────────────────────────────────────────────────────

def run_split(resp_path: str, judge_path: str, out_dir: str, split: str):
    print(f"\n{'='*60}")
    print(f"Processing {split}")
    print(f"{'='*60}")

    vis_dir = os.path.join(out_dir, "visuals")
    os.makedirs(vis_dir, exist_ok=True)

    df = load_and_join(resp_path, judge_path)
    df = compute_composite(df)

    n_imputed = df["composite_response_score_imputed"].sum()
    print(f"  Samples: {len(df)}  imputed: {int(n_imputed)}")
    print(f"  Avg final weighted score: {df['final_weighted_score'].mean():.4f}")

    scores_df  = build_scores_csv(df)
    summary    = build_summary(df)
    by_dec     = build_by_decision(df)
    config     = build_config(resp_path, judge_path, split)

    scores_df.to_csv(os.path.join(out_dir, "final_composite_scores.csv"), index=False)
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, "final_composite_summary.csv"), index=False)
    by_dec.to_csv(os.path.join(out_dir, "final_composite_by_decision.csv"), index=False)

    with open(os.path.join(out_dir, "final_composite_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    report_md = build_report_md(summary, by_dec, split)
    with open(os.path.join(out_dir, "final_composite_report.md"), "w") as f:
        f.write(report_md)

    print("  Generating visuals...")
    fig_score_distribution(df, os.path.join(vis_dir, "final_weighted_score_distribution.png"))
    fig_score_by_true_decision(df, by_dec, os.path.join(vis_dir, "final_score_by_true_decision.png"))
    fig_correct_vs_wrong(df, os.path.join(vis_dir, "decision_correct_vs_response_quality.png"))
    fig_component_breakdown(df, os.path.join(vis_dir, "score_component_breakdown.png"))

    print("  Done.")
    print(f"  Summary: {summary}")
    return summary, by_dec


def main():
    # Dev set
    dev_summary, dev_by_dec = run_split(
        resp_path  = os.path.join(BASE, "outputs/stage2_v2_dev_set/stage2_response_output.csv"),
        judge_path = os.path.join(BASE, "outputs/stage2_v2_dev_set/eval_ab/judge_results.csv"),
        out_dir    = os.path.join(BASE, "outputs/stage2_v2_dev_set/final_composite"),
        split      = "Dev Set (val.jsonl)",
    )

    # Test set
    test_summary, test_by_dec = run_split(
        resp_path  = os.path.join(BASE, "outputs/stage2_v2_test_set/test_response_output.csv"),
        judge_path = os.path.join(BASE, "outputs/stage2_v2_test_set/eval_ab/judge_results.csv"),
        out_dir    = os.path.join(BASE, "outputs/stage2_v2_test_set/final_composite"),
        split      = "Test Set (test.jsonl)",
    )

    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"\nDev  — avg_final_weighted_score: {dev_summary['avg_final_weighted_score']:.4f}  "
          f"({dev_summary['avg_final_weighted_score_pct']:.2f}%)")
    print(f"Test — avg_final_weighted_score: {test_summary['avg_final_weighted_score']:.4f}  "
          f"({test_summary['avg_final_weighted_score_pct']:.2f}%)")


if __name__ == "__main__":
    main()
