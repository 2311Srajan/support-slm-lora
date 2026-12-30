"""Build the browser demo: merge each LoRA adapter, export to ONNX, quantize to 8 bits, then score what will be served."""
import argparse
import json
import shutil
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import DATA, SETS, labels, read_jsonl  # noqa: E402

# name on the site -> adapter in this repo, and the lowest acceptable score on messy test 2 after quantizing
MODELS = {"before": ("adapter_encoder", 0), "after": ("adapter_encoder_casual", 80),
          "regional": ("adapter_encoder_regional", 70)}      # seed 1, chosen before its scores were seen


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def build(name, adapter, base, out):
    names = labels()
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(names), attn_implementation="eager",
        id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)})
    model = PeftModel.from_pretrained(model, str(ROOT / adapter)).merge_and_unload().eval()
    folder = out / "models" / name
    (folder / "onnx").mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(folder)
    tok.save_pretrained(folder)
    full, small = folder / "full.onnx", folder / "onnx" / "model_quantized.onnx"
    enc = tok(["refund kab aayega", "where is it"], padding=True, return_tensors="pt")
    torch.onnx.export(Logits(model), (enc["input_ids"], enc["attention_mask"]), str(full), dynamo=False, opset_version=17,
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={k: {0: "batch", 1: "length"} for k in ("input_ids", "attention_mask")} | {"logits": {0: "batch"}})
    quantize_dynamic(str(full), str(small), weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
    full.unlink()
    run = ort.InferenceSession(str(small), providers=["CPUExecutionProvider"])
    scores = {}
    tests = {s: read_jsonl(DATA / f"{s}.jsonl") for s in SETS}
    for r in read_jsonl(DATA / "regional_test.jsonl"):
        tests.setdefault(r["style"], []).append(r)
    for s, rows in tests.items():
        right = 0
        for r in rows:
            enc = tok(r["text"], truncation=True, max_length=64, return_tensors="np")
            logits = run.run(None, {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")})[0]
            right += names[int(logits.argmax())] == r["intent"]
        scores[s] = {"correct": right, "n": len(rows)}
    return {"mb": round(small.stat().st_size / 1e6), "scores": scores}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="distilbert-base-uncased")
    ap.add_argument("--out", default=str(ROOT / "_site"))
    ap.add_argument("--no-check", action="store_true", help="skip the score check (for a dry run on dummy weights)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    shutil.copy(ROOT / "site" / "index.html", out / "index.html")
    (out / ".nojekyll").touch()
    info = {}
    for name, (adapter, floor) in MODELS.items():
        info[name] = build(name, adapter, args.base, out)
        print(name, info[name], flush=True)
        if not args.no_check and info[name]["scores"]["messy_test_v2"]["correct"] < floor:
            raise SystemExit(f"{name}: the quantized model scores too low to publish")
    (out / "info.json").write_text(json.dumps(info, indent=1) + "\n")


if __name__ == "__main__":
    main()
