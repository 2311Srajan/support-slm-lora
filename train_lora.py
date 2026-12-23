"""LoRA fine-tuning of a small open model to answer with one ticket intent."""
import argparse
import json
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from common import DATA, REPORTS, ROOT, messages, read_jsonl


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def encode(tok, row):
    prompt = tok.apply_chat_template(messages(row["text"]), tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(row["intent"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return p + a, [-100] * len(p) + a          # loss only on the answer


def collate(batch, pad):
    width = max(len(ids) for ids, _ in batch)
    ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in batch])
    lab = torch.tensor([y + [-100] * (width - len(y)) for _, y in batch])
    att = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in batch])
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="use fewer tickets for a quick check")
    ap.add_argument("--out", default=str(ROOT / "adapter"))
    args = ap.parse_args()

    torch.manual_seed(7)
    rng = random.Random(7)
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"device {device}, training {trainable:,} of {total:,} parameters ({trainable / total:.2%})")

    train = read_jsonl(DATA / "train.jsonl")
    dev = read_jsonl(DATA / "dev.jsonl")
    if args.limit:
        train, dev = train[:args.limit], dev[:args.limit]
    train, dev = [encode(tok, r) for r in train], [encode(tok, r) for r in dev]
    steps = args.epochs * -(-len(train) // args.batch)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, max(1, steps // 20), steps)

    def dev_loss():
        model.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, len(dev), args.batch):
                b = {k: v.to(device) for k, v in collate(dev[i:i + args.batch], pad).items()}
                losses.append(model(**b).loss.item())
        model.train()
        return sum(losses) / len(losses)

    history, start, step = [{"epoch": 0, "dev_loss": round(dev_loss(), 4)}], time.time(), 0
    model.train()
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train)
        running = 0.0
        for i in range(0, len(train), args.batch):
            b = {k: v.to(device) for k, v in collate(train[i:i + args.batch], pad).items()}
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            running += loss.item(); step += 1
            if step % 25 == 0:
                print(f"step {step}/{steps}  loss {loss.item():.4f}  {time.time() - start:.0f}s", flush=True)
        history.append({"epoch": epoch, "train_loss": round(running / -(-len(train) // args.batch), 4),
                        "dev_loss": round(dev_loss(), 4)})
        print(history[-1])
    seconds = round(time.time() - start, 1)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "training.json").write_text(json.dumps({
        "model": args.model, "device": device, "tickets": len(train), "epochs": args.epochs,
        "rank": args.rank, "lr": args.lr, "trainable_parameters": trainable,
        "total_parameters": total, "seconds": seconds, "history": history}, indent=1))
    print(f"done in {seconds}s, adapter saved to {args.out}")


if __name__ == "__main__":
    main()
