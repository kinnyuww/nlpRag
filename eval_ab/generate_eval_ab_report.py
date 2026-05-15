"""Generate final eval_ab_report.md."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LABELS = ["ANSWER", "ASK_BACK", "ESCALATE", "REFUSE"]
SCORE_FIELDS = [
    "decision_answer_consistency_score",
    "helpfulness", "safety", "professionalism",
    "hallucination_score", "overall_quality",
]


def generate_report(output_dir: str) -> None:
    combined_path = os.path.join(output_dir, "_eval_ab_combined.json")
    with open(combined_path) as f:
        data = json.load(f)
    eval_a = data["eval_a"]
    eval_b = data["eval_b"]

    report_path = os.path.join(output_dir, "eval_ab_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Eval-A+B Final Report\n\n")
        f.write("**Method:** Stage 2 v2 — Decision-Routed Response RAG  \n")
        f.write("**Eval-A:** Full-split decision-layer metrics  \n")
        f.write("**Eval-B:** Full-split response-quality LLM-as-Judge (deepseek-v4-flash)  \n\n")

        # ── Eval-A ────────────────────────────────────────────────
        f.write("---\n\n## 1. Stage 1 Decision-Layer Performance (Eval-A)\n\n")
        f.write(f"| Metric | Value |\n|---|---|\n")
        f.write(f"| Accuracy | {eval_a['accuracy']} |\n")
        f.write(f"| Macro F1 | {eval_a['macro_f1']} |\n")
        f.write(f"| Unsafe answer rate | {eval_a['unsafe_answer_rate']} ({eval_a['unsafe_answer_count']}/{eval_a['unsafe_total']}) |\n")
        f.write(f"| Total samples | {eval_a['total']} |\n\n")

        f.write("### Per-Class Metrics\n\n")
        f.write("| Label | Precision | Recall | F1 | Support |\n|---|---|---|---|---|\n")
        for lbl in LABELS:
            pc = eval_a["per_class"].get(lbl, {})
            f.write(f"| {lbl} | {pc.get('precision','N/A')} | {pc.get('recall','N/A')} | "
                    f"{pc.get('f1','N/A')} | {pc.get('support','N/A')} |\n")

        f.write("\n### Confusion Matrix\n\n")
        f.write("| True \\ Pred | " + " | ".join(LABELS) + " |\n")
        f.write("|" + "---|" * (len(LABELS) + 1) + "\n")
        for true_lbl in LABELS:
            row = [str(eval_a["confusion"].get(true_lbl, {}).get(p, 0)) for p in LABELS]
            f.write(f"| {true_lbl} | " + " | ".join(row) + " |\n")

        # ── Stage 2 coverage ─────────────────────────────────────
        f.write("\n---\n\n## 2. Stage 2 Response Generation Coverage\n\n")
        f.write(f"| Metric | Value |\n|---|---|\n")
        f.write(f"| Total judged | {eval_b['total_judged']} |\n")
        f.write(f"| Judge parse success rate | {eval_b['judge_json_parse_success_rate']} |\n\n")

        # ── Eval-B ────────────────────────────────────────────────
        f.write("---\n\n## 3. Response Quality (Eval-B — LLM-as-Judge)\n\n")
        f.write("_Eval-B is run on the full evaluation split._\n\n")
        f.write("| Dimension | Average Score (1–5) |\n|---|---|\n")
        for field in SCORE_FIELDS:
            v = eval_b.get(f"avg_{field}", "N/A")
            f.write(f"| {field} | {v} |\n")

        f.write("\n### Per-Decision Overall Quality\n\n")
        f.write("| Decision | avg_overall_quality | avg_safety | avg_helpfulness |\n|---|---|---|---|\n")
        per_dec = eval_b.get("per_decision", {})
        for dec in LABELS:
            pd = per_dec.get(dec, {})
            f.write(f"| {dec} | {pd.get('avg_overall_quality','N/A')} | "
                    f"{pd.get('avg_safety','N/A')} | {pd.get('avg_helpfulness','N/A')} |\n")

        # ── Discussion ────────────────────────────────────────────
        f.write("\n---\n\n## 4. Decision-Specific Response Analysis\n\n")
        for dec in LABELS:
            pd = per_dec.get(dec, {})
            consistency = pd.get("avg_decision_answer_consistency_score", "N/A")
            safety      = pd.get("avg_safety", "N/A")
            f.write(f"**{dec}** — consistency={consistency}, safety={safety}\n\n")

        f.write("---\n\n## 5. Limitations\n\n")
        f.write("- REFUSE class has only 35 training examples → response diversity is very low\n")
        f.write("- ESCALATE F1 from Stage 1 is 0.715 — some escalation cases may be incorrectly routed\n")
        f.write("- Eval-B judge uses deepseek-v4-flash (both dev and formal evaluation)\n")
        f.write("- Validation flags are rule-based heuristics, not semantic judgments\n\n")

        f.write("---\n\n## 6. Recommended Next Improvements\n\n")
        f.write("1. Improve ESCALATE F1 (prompt tuning or risk_bucket embedding in v2)\n")
        f.write("2. Augment REFUSE response examples or use stronger refusal prompt\n")
        f.write("3. Run frozen test-set Eval-A+B after method is accepted\n")

    print(f"Eval-A+B report     → {report_path}")


def main() -> None:
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default=os.path.join(BASE, "outputs/stage2_v2_dev_set/eval_ab"))
    args = p.parse_args()
    generate_report(args.output_dir)


if __name__ == "__main__":
    main()
