# Support SLM: LoRA vs a hosted API

[![tests](https://github.com/2311Srajan/support-slm-lora/actions/workflows/tests.yml/badge.svg)](https://github.com/2311Srajan/support-slm-lora/actions)

**Question:** can a small open model, fine-tuned on support tickets, sort them as well as a large hosted model, for less time and money?

By Srajan Mishra. **Status:** the baseline and the LoRA-tuned DistilBERT are measured. Qwen and Gemini are ready to run but not measured yet, so this repo does not claim to beat Gemini.

## Task

Read one customer message and answer with one of 27 intents, such as `track_order` or `get_refund`. Qwen and Gemini get the same prompt. An answer that is not exactly one known intent counts as wrong.

## Results so far

| System | Bitext test (135) | Messy test 1 (108) | **Messy test 2, new (108)** | p50 per ticket |
|---|---|---|---|---|
| TF-IDF, Bitext data only | 133 (98.5%) | 53 (49.1%) | 52 (48.1%) | 1 ms |
| DistilBERT + LoRA, Bitext data only | 135 (100%) | 62 (57.4%) | 54 (50.0%) | 22-28 ms |
| TF-IDF, with casual tickets | 133 (98.5%) | 86 (79.6%) | 73 (67.6%) | 1 ms |
| **DistilBERT + LoRA, with casual tickets** | 134 (99.3%) | 94 (87.0%) | **85 (78.7%)** | 24-28 ms |
| Qwen2.5-0.5B-Instruct, with and without LoRA | not run yet | | | |
| Gemini 3.5 Flash-Lite | not run yet | | | |

Measured on 2 CPU cores, one ticket at a time. LoRA trained 906,267 of 67.9M parameters, including the classifier head, in 6 to 7 minutes on the same CPU.

**What failed first.** Trained only on Bitext, both systems looked almost perfect on the Bitext test and then got about half of real-style messages wrong. The cause was the data: Bitext has no Hinglish and little casual English.

**What fixed it.** 270 casual tickets, 10 per intent, 6 in Hinglish and 4 in English. On messy test 2 the LoRA model went from 54 to 85 correct (exact McNemar p < 0.001). Hinglish went from 17/54 to 38/54.

**What is still wrong.**

- About 1 in 5 messy messages is still sorted wrongly, and Hinglish is weaker (38/54) than English (47/54). It confuses `track_refund` with `get_refund`, and `track_order` with `delivery_period`.
- More data helped more than the bigger model did. With the same casual tickets, TF-IDF reaches 73 against 85 for LoRA (p = 0.07), at about 1/20 of the time per ticket.
- Each model was trained once, with one seed.

**How the test was kept fair.** Messy test 1 had already been scored when the casual tickets were written, so messy test 2 was written for this comparison and no model was changed after scoring it. No test wording is in the training data. One limit remains: the same AI assistant wrote the casual tickets and both messy tests, so real customer messages could be harder.

## Run it

Needs Python 3.10 or newer and a few GB of free disk space. The first run downloads the models from Hugging Face. To repeat only the DistilBERT result, run `python evaluate.py encoder_casual`; the trained adapters are in this repo. To train it again, run `python train_encoder.py --casual --out adapter_encoder_casual`.

```bash
export GEMINI_API_KEY=...     # optional; leave it out to skip Gemini
bash run.sh
```

The table is printed at the end and saved in `reports/comparison.md`. If the Gemini free tier stops the run, run the same command later and it continues.

## Data

- **Train (2,700), dev (135), Bitext test (135):** from the [Bitext customer support dataset](https://github.com/bitext/customer-support-llm-chatbot-training-dataset), licensed CDLA-Sharing-1.0. It is generated from templates. Tickets with the same words, ignoring order, case and punctuation, were removed before splitting.
- **Casual training tickets (270)** and **messy tests 1 and 2 (108 each):** short English and Hinglish messages, written with an AI assistant for this project. They are not real customer tickets, and no person has checked the labels yet.

## Method

- DistilBERT: LoRA rank 16 on the query and value layers, 6 epochs. The casual tickets are repeated 3 times per epoch to give them weight.
- Qwen: LoRA rank 16 on the attention layers, 2 epochs; the loss covers only the answer.
- Settings were fixed before scoring. The dev set only tracks progress.
- Each ticket is asked once, one at a time. Gemini times include the network.
- Gemini cost uses its reported token counts, including thinking tokens. Check the prices in `compare.py` against Google's pricing page before quoting a cost.

## Limits

- The test sets are small, so a gap of a few points may be chance. The score files include 95% intervals.
- Some intents overlap, such as `get_invoice` and `check_invoice`.
- Sorting tickets is one step. This does not test full replies.

## Files

`prepare_data.py` builds the data, `train_encoder.py` trains DistilBERT, `train_lora.py` trains Qwen, `evaluate.py` scores one system, `compare.py` makes the table, and `tests/` holds 12 checks. The code was written with an AI coding assistant.
