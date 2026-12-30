"""LoRA fine-tuning of DistilBERT as a ticket classifier. Runs on a laptop CPU in minutes."""
import argparse
import json
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import DATA, REPORTS, ROOT, labels, read_jsonl, training_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--casual", action="store_true", help="add the casual English and Hinglish tickets")
    ap.add_argument("--regional", action="store_true", help="add the casual tickets and the Marathi and Tamil tickets")
    ap.add_argument("--out", default=str(ROOT / "adapter_encoder"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    names = labels()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(names))
    model = get_peft_model(model, LoraConfig(
        task_type="SEQ_CLS", r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules=["q_lin", "v_lin"], modules_to_save=["pre_classifier", "classifier"]))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"training {trainable:,} of {total:,} parameters")

    def batches(rows):
        for i in range(0, len(rows), args.batch):
            part = rows[i:i + args.batch]
            enc = tok([r["text"] for r in part], padding=True, truncation=True, max_length=64, return_tensors="pt")
            yield enc, torch.tensor([names.index(r["intent"]) for r in part])

    train, dev = training_rows(args.casual or args.regional, regional=args.regional), read_jsonl(DATA / "dev.jsonl")
    steps = args.epochs * -(-len(train) // args.batch)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, steps // 20, steps)
    history, start = [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        losses = []
        for enc, y in batches(train):
            loss = model(**enc, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            right = sum((model(**enc).logits.argmax(-1) == y).sum().item() for enc, y in batches(dev))
        history.append({"epoch": epoch, "train_loss": round(sum(losses) / len(losses), 4),
                        "dev_correct": right, "dev_n": len(dev)})
        print(history[-1], f"{time.time() - start:.0f}s", flush=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / ("training_encoder_regional.json" if args.regional else
                "training_encoder_casual.json" if args.casual else "training_encoder.json")).write_text(json.dumps({
        "model": "distilbert-base-uncased", "rows_per_epoch": len(train), "epochs": args.epochs, "rank": args.rank,
        "lr": args.lr, "seed": args.seed, "trainable_parameters": trainable, "total_parameters": total,
        "seconds": round(time.time() - start, 1), "history": history}, indent=1))


if __name__ == "__main__":
    main()
