# Support SLM: LoRA vs a hosted API

**Question:** can a small open model, fine-tuned on support tickets, sort them as well as a large hosted model, for less time and money?

By Srajan Mishra. **Status:** the baseline and the LoRA-tuned DistilBERT are measured. Qwen and Gemini are ready to run but not measured yet, so this repo does not claim to beat Gemini.

## Task

Read one customer message and answer with one of 27 intents, such as `track_order` or `get_refund`. Qwen and Gemini get the same prompt. An answer that is not exactly one known intent counts as wrong.

## Results so far

| System | Bitext test (135) | Messy test (108) | p50 / p95 on messy |
|---|---|---|---|
| TF-IDF + logistic regression | 133/135 (98.5%) | 53/108 (49.1%) | 1.4 / 1.9 ms |
| **DistilBERT + LoRA** | **135/135 (100%)** | **62/108 (57.4%)** | 28 / 36 ms |
| Qwen2.5-0.5B-Instruct, with and without LoRA | not run yet | not run yet | |
| Gemini 3.5 Flash-Lite | not run yet | not run yet | |

Measured on 2 CPU cores, one ticket at a time. LoRA trained 906,267 of 67.9M parameters, including the classifier head, in about 6 minutes on the same CPU.

**What worked.** LoRA got 9 more messy tickets right than the baseline.

**What did not.**

- It is still wrong on 4 in 10 messy messages, although both systems look almost perfect on the Bitext test. A high score there says little about real wording.
- The gain is on English: 37/54 against 30/54. On Hinglish it is 25/54 against 23/54. The training data has no Hinglish, and DistilBERT was pretrained on English.
- It is about 20 times slower than the baseline.
- The gain could be chance. LoRA alone was right on 17 tickets and the baseline alone on 8 (exact McNemar p = 0.11). This is one training run with one seed.

**Next.** Add varied Hinglish training tickets, write a new test set, and run Qwen and Gemini.

## Run it

Needs Python 3.10 or newer and a few GB of free disk space. The first run downloads the models from Hugging Face. To repeat only the DistilBERT result, run `python train_encoder.py` and `python evaluate.py encoder`; the trained adapter is in `adapter_encoder/`.

```bash
export GEMINI_API_KEY=...     # optional; leave it out to skip Gemini
bash run.sh
```

The table is printed at the end and saved in `reports/comparison.md`. If the Gemini free tier stops the run, run the same command later and it continues.

## Data

- **Train (2,700), dev (135), Bitext test (135):** from the [Bitext customer support dataset](https://github.com/bitext/customer-support-llm-chatbot-training-dataset), licensed CDLA-Sharing-1.0. It is generated from templates. Tickets with the same words, ignoring order, case and punctuation, were removed before splitting.
- **Messy test (108):** short English and Hinglish messages, 4 per intent, written with an AI assistant for this project. They are not real customer tickets, and no person has checked the labels yet.

## Method

- DistilBERT: LoRA rank 16 on the query and value layers, 6 epochs.
- Qwen: LoRA rank 16 on the attention layers, 2 epochs; the loss covers only the answer.
- Settings were fixed before scoring. The dev set only tracks progress.
- Each ticket is asked once, one at a time. Gemini times include the network.
- Gemini cost uses its reported token counts, including thinking tokens. Check the prices in `compare.py` against Google's pricing page before quoting a cost.

## Limits

- The test sets are small, so a gap of a few points may be chance. The score files include 95% intervals.
- Some intents overlap, such as `get_invoice` and `check_invoice`.
- Sorting tickets is one step. This does not test full replies.

## Files

`prepare_data.py` builds the data, `train_encoder.py` trains DistilBERT, `train_lora.py` trains Qwen, `evaluate.py` scores one system, `compare.py` makes the table, and `tests/` holds 11 checks. The code was written with an AI coding assistant.
