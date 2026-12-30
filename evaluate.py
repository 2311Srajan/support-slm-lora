"""Score one system on both test sets. Every ticket is asked once, one at a time."""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

from common import DATA, REPORTS, ROOT, SETS, labels, messages, parse, read_jsonl, score, system_prompt, training_rows, write_jsonl


def tfidf(casual=False, regional=False):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    train = training_rows(casual, regional=regional)
    model = make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        LogisticRegression(max_iter=2000, C=10))
    model.fit([r["text"] for r in train], [r["intent"] for r in train])
    return lambda text: {"reply": model.predict([text])[0]}


def local(name, adapter):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train_lora import pick_device
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32 if device == "cpu" else torch.float16)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.to(device).eval()

    def ask(text):
        prompt = tok.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=16, do_sample=False,
                                 repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        new = out[0, ids["input_ids"].shape[1]:].tolist()      # .tolist() waits for the GPU
        return {"reply": tok.decode(new, skip_special_tokens=True),
                "in_tokens": ids["input_ids"].shape[1], "out_tokens": len(new)}
    return ask


def encoder(adapter, base):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    names = labels()
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(names))
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()

    def ask(text):
        enc = tok(text, truncation=True, max_length=64, return_tensors="pt")
        with torch.no_grad():
            return {"reply": names[model(**enc).logits.argmax(-1).item()]}
    return ask


def gemini(name):
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY first")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent"

    def ask(text):
        body = json.dumps({
            "systemInstruction": {"parts": [{"text": system_prompt()}]},
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {"temperature": 0},
        }).encode()
        req = urllib.request.Request(url, body, {"Content-Type": "application/json", "x-goog-api-key": api_key})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        use = data.get("usageMetadata", {})
        return {"reply": "".join(p.get("text", "") for p in parts if not p.get("thought")),
                "in_tokens": use.get("promptTokenCount", 0),
                "out_tokens": use.get("candidatesTokenCount", 0) + use.get("thoughtsTokenCount", 0)}
    return ask


def with_retry(ask, text, tries=6):
    """Only rate limits and server errors are retried. The clock covers the successful call."""
    for attempt in range(tries):
        start = time.perf_counter()
        try:
            result = ask(text)
            result["ms"] = (time.perf_counter() - start) * 1000
            return result
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise SystemExit(f"Gemini error {err.code}: {err.read().decode()[:400]}\n"
                                 "Finished tickets are saved. Run the same command later to continue.")
            wait = min(60, 5 * 2 ** attempt)
            print(f"  {err.code}, waiting {wait}s", flush=True)
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system", choices=["tfidf", "tfidf_casual", "encoder", "encoder_casual", "base", "lora", "gemini"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=str(ROOT / "adapter"))
    ap.add_argument("--encoder-base", default="distilbert-base-uncased")
    ap.add_argument("--encoder-adapter", default=str(ROOT / "adapter_encoder"))
    ap.add_argument("--gemini-model", default="gemini-3.5-flash-lite")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds between Gemini calls (free tier)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="ignore saved answers")
    args = ap.parse_args()
    ask = {"tfidf": tfidf, "tfidf_casual": lambda: tfidf(True), "encoder": lambda: encoder(args.encoder_adapter, args.encoder_base),
           "encoder_casual": lambda: encoder(args.encoder_adapter + "_casual", args.encoder_base),
           "base": lambda: local(args.model, None),
           "lora": lambda: local(args.model, args.adapter),
           "gemini": lambda: gemini(args.gemini_model)}[args.system]()
    known = set(labels())
    REPORTS.mkdir(exist_ok=True)
    name = args.gemini_model if args.system == "gemini" else args.system
    report = {"system": args.system, "model": {"tfidf": "TF-IDF + logistic regression",
              "tfidf_casual": "TF-IDF + logistic regression", "encoder": "DistilBERT",
              "encoder_casual": "DistilBERT",
              "gemini": args.gemini_model}.get(args.system, args.model), "sets": {}}
    if args.system != "gemini":
        for _ in range(3):
            ask("warm up, not scored")
    for set_name in SETS:
        rows = read_jsonl(DATA / f"{set_name}.jsonl")
        rows = rows[:args.limit] if args.limit else rows
        path = REPORTS / f"answers_{name}_{set_name}.jsonl"
        # only Gemini resumes, because its free tier can stop a run half way
        done = read_jsonl(path) if args.system == "gemini" and path.exists() and not args.fresh else []
        for i, row in enumerate(rows[len(done):], start=len(done) + 1):
            got = with_retry(ask, row["text"])
            done.append({**row, "pred": parse(got["reply"], known), "reply": got["reply"][:80],
                         "ms": round(got["ms"], 3), "in_tokens": got.get("in_tokens", 0),
                         "out_tokens": got.get("out_tokens", 0)})
            write_jsonl(path, done)
            if i % 25 == 0:
                print(f"  {set_name} {i}/{len(rows)}", flush=True)
            if args.system == "gemini" and args.pause:
                time.sleep(args.pause)
        report["sets"][set_name] = score(done)
        s = report["sets"][set_name]
        print(f"{name} {set_name}: {s['correct']}/{s['n']}  p50 {s['p50_ms']} ms  p95 {s['p95_ms']} ms")
    (REPORTS / f"score_{name}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
