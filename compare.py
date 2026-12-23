"""Print and save one table from the score files that exist."""
import argparse
import json

from common import REPORTS

SHORT = {"tfidf_casual": "{} + casual tickets", "encoder_casual": "{} + LoRA + casual tickets", "tfidf": "TF-IDF + logistic regression", "encoder": "{} + LoRA",
         "base": "{} (no fine-tuning)", "lora": "{} + LoRA", "gemini": "{}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-price", type=float, default=0.30, help="Gemini USD per 1M input tokens")
    ap.add_argument("--out-price", type=float, default=2.50, help="Gemini USD per 1M output tokens")
    args = ap.parse_args()
    reports = [json.loads(p.read_text()) for p in REPORTS.glob("score_*.json")]
    reports.sort(key=lambda r: list(SHORT).index(r["system"]))
    out = ["| System | Bitext test | Messy test 1 | Messy test 2 | p50 / p95 (messy 2) | Invalid answers |", "|---|---|---|---|---|---|"]
    gem = None
    for r in reports:
        a, m, b = (r["sets"][n] for n in ("bitext_test", "messy_test", "messy_test_v2"))
        name = SHORT[r["system"]].format(r["model"].split("/")[-1])
        out.append(f"| {name} | {a['correct']}/{a['n']} ({a['accuracy']:.1%}) | {m['correct']}/{m['n']} ({m['accuracy']:.1%}) | {b['correct']}/{b['n']} "
                   f"({b['accuracy']:.1%}) | {b['p50_ms']} / {b['p95_ms']} ms | {a['invalid'] + m['invalid'] + b['invalid']} |")
        if r["system"] == "gemini":
            n = a["n"] + m["n"] + b["n"]
            gem = ((a["in_tokens"] + m["in_tokens"] + b["in_tokens"]) * args.in_price
                   + (a["out_tokens"] + m["out_tokens"] + b["out_tokens"]) * args.out_price) / 1e6 / n
            out_gem = name
    if gem:
        out += ["", f"**Cost.** {out_gem}: ${gem * 1000:.3f} per 1,000 tickets at ${args.in_price} in / "
                    f"${args.out_price} out per 1M tokens."]
        for r in reports:
            if r["system"] == "lora":
                per_hour = 3_600_000 / r["sets"]["messy_test_v2"]["p50_ms"]
                out.append(f"The fine-tuned model handles about {per_hour:,.0f} tickets an hour, one at a time, on this "
                           f"machine. It is cheaper than Gemini only if the machine is kept busy and costs less than "
                           f"${per_hour * gem:.2f} an hour.")
    text = "\n".join(out)
    print(text)
    (REPORTS / "comparison.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
