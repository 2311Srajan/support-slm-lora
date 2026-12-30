# Support SLM: LoRA vs a hosted API

[![tests](https://github.com/2311Srajan/support-slm-lora/actions/workflows/tests.yml/badge.svg)](https://github.com/2311Srajan/support-slm-lora/actions)

**Question:** can a small open model, fine-tuned on support tickets, sort them as well as a large hosted model, for less time and money?

**Live demo:** https://2311srajan.github.io/support-slm-lora/ (two LoRA models run in your browser; the first run downloads about 130 MB)

By Srajan Mishra. **Status:** the baseline and the LoRA-tuned DistilBERT are measured. Qwen and Gemini are ready to run but not measured yet, so this repo does not claim to beat Gemini.

## Task

Read one customer message and answer with one of 27 intents, such as `track_order` or `get_refund`. Qwen and Gemini get the same prompt. An answer that is not exactly one known intent counts as wrong.

## Results so far

### Over 5 seeds

Mean ± sample SD of correct answers over seeds 1 to 5, which were chosen before training. The old numbers come from one earlier run with seed 7, which is not in the mean.

| System | Test | Mean ± SD, 5 seeds | Accuracy | Range | Old, seed 7 | Change (points) |
|---|---|---|---|---|---|---|
| DistilBERT + LoRA, Bitext data only | Bitext test (135) | 133.6 ± 0.9 | 99.0% ± 0.7 | 133-135 | 135 (100%) | -1.0 |
| | Messy test 1 (108) | 62.4 ± 1.9 | 57.8% ± 1.8 | 60-65 | 62 (57.4%) | +0.4 |
| | Messy test 2 (108) | 55.4 ± 3.2 | 51.3% ± 3.0 | 52-60 | 54 (50.0%) | +1.3 |
| **DistilBERT + LoRA, with casual tickets** | Bitext test (135) | 133.2 ± 0.4 | 98.7% ± 0.3 | 133-134 | 134 (99.3%) | -0.6 |
| | Messy test 1 (108) | 90.8 ± 1.8 | 84.1% ± 1.7 | 89-93 | 94 (87.0%) | -3.0 |
| | **Messy test 2 (108)** | **80.8 ± 2.8** | **74.8% ± 2.6** | 77-84 | 85 (78.7%) | -3.9 |

**The old numbers for the casual model were on the lucky side.** On both messy tests, seed 7 scored higher than all five new seeds. Use the means as the better estimate. The casual tickets still help clearly: on messy test 2 the worst casual seed (77) beats the best Bitext-only seed (60).

The new runs used the same data and training settings, but on an Apple M1 with possibly different package versions, so small differences may not come only from the seed. Every run is in [reports/seeds.md](reports/seeds.md).

### Marathi and Tamil, over 5 seeds

I added 324 short tickets, 162 each in Marathi and Tamil typed in English letters, and retrained with the same settings and seeds. The test has 54 messages per language and was fixed before training.

| System | Bitext test | Messy test 1 | Messy test 2 | Marathi (54) | Tamil (54) |
|---|---|---|---|---|---|
| LoRA, Bitext only | 99.0% ± 0.7 | 57.8% ± 1.8 | 51.3% ± 3.0 | 24.1% ± 2.3 | 31.9% ± 2.4 |
| LoRA, + English and Hinglish | 98.7% ± 0.3 | 84.1% ± 1.7 | 74.8% ± 2.6 | 47.0% ± 4.3 | 41.5% ± 3.6 |
| LoRA, + English, Hinglish, Marathi, Tamil | 99.0% ± 0.4 | 82.0% ± 1.1 | 73.0% ± 2.0 | 58.1% ± 2.8 | 58.9% ± 5.5 |
| TF-IDF, + English and Hinglish (one run) | 98.5% | 79.6% | 67.6% | 51.9% | 48.1% |
| **TF-IDF, + English, Hinglish, Marathi, Tamil (one run)** | 98.5% | 83.3% | 64.8% | **75.9%** | **77.8%** |

- **TF-IDF beats LoRA on Marathi and Tamil**, by about 18 points. The next section tests whether multilingual pretraining closes the gap.
- LoRA improved on both languages but still gets about 4 in 10 messages wrong.
- Adding the two languages cost LoRA about 2 points on each messy test, which is within the spread between seeds.
- An AI assistant wrote these tickets and the test. **No native speaker has checked them**, so treat the numbers as a first look. Every run is in [reports/regional.md](reports/regional.md).

### Does multilingual pretraining close the gap?

The [plan](reports/multilingual_plan.md) was committed before training. Same tickets, settings and seeds 1 to 5 for every model, trained on GitHub Actions with `multilingual.py`.

| System | Dev (135) | Messy test 2 | Marathi (54) | Tamil (54) | Marathi and Tamil, minus TF-IDF (95% interval) |
|---|---|---|---|---|---|
| **TF-IDF (one run)** | | 64.8% | **75.9%** | **77.8%** | |
| LoRA, DistilBERT English | 98.2% | **73.5% ± 1.9** | 57.8% ± 0.8 | 59.3% ± 2.9 | -18.3 (-27.8 to -8.9) |
| LoRA, DistilBERT multilingual | 96.7% | 66.1% ± 2.0 | 60.4% ± 2.8 | 65.6% ± 2.8 | -13.9 (-21.5 to -6.1) |
| LoRA, MuRIL, 6 epochs | 58.8% | 48.5% ± 6.1 | 46.7% ± 10.4 | 43.3% ± 9.9 | -31.9 (-40.6 to -23.1) |
| LoRA, MuRIL, 15 epochs | 81.0% | 65.7% ± 6.3 | 57.0% ± 2.7 | 56.3% ± 6.6 | -20.2 (-28.7 to -11.5) |

- **No, not for DistilBERT.** The multilingual version is still about 14 points behind TF-IDF.
- **Open for MuRIL.** It did not fit even the dev set with these settings, so this is not a fair test of it.
- Whole words alone give TF-IDF 68.5% and 70.4%, so pieces of words are not the only reason it wins (exploratory: [reports/why_tfidf.md](reports/why_tfidf.md)).

Every run is in [reports/multilingual.md](reports/multilingual.md). **Paper draft, not peer reviewed:** [paper/paper.pdf](paper/paper.pdf).

### Single run, seed 7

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

**What is still wrong.** Counts are from the seed 7 run unless stated.

- About 1 in 5 messy messages (1 in 4 on messy test 2 over 5 seeds) is still sorted wrongly, and Hinglish is weaker (38/54) than English (47/54). It confuses `track_refund` with `get_refund`, and `track_order` with `delivery_period`.
- More data helped more than the bigger model did. With the same casual tickets, TF-IDF reaches 73 against 85 for LoRA (p = 0.07), at about 1/20 of the time per ticket.
- Over 5 seeds, the LoRA model with casual tickets averages 80.8 on messy test 2, so its lead over TF-IDF (73) is smaller than the single run showed.

**Which casual data helps?** `ablation.py` retrains the TF-IDF model on subsets of the casual tickets (5 random subsets, mean ± sample SD). With the same 108 extra tickets, messy test 2 reaches 51.9% with English only, 57.8% ± 1.5 with a mix and **60.9% ± 0.8 with Hinglish only**. It reaches 67.6% with all 270 and is still rising. This covers TF-IDF only, not LoRA. Full table: [reports/ablation.md](reports/ablation.md).

**How the test was kept fair.** Messy test 1 had already been scored when the casual tickets were written, so messy test 2 was written for this comparison and no model was changed after scoring it. No test wording is in the training data. One limit remains: the same AI assistant wrote the casual tickets and both messy tests, so real customer messages could be harder.

## Run it

Needs Python 3.10 or newer and a few GB of free disk space. The first run downloads the models from Hugging Face. To repeat only the DistilBERT result, run `python evaluate.py encoder_casual`; the trained adapters are in this repo. To train it again, run `python train_encoder.py --casual --out adapter_encoder_casual`. To repeat the 5-seed runs, run `bash run_seeds.sh` after `run.sh` has created `.venv`, then `bash run_regional.sh` for Marathi and Tamil.

```bash
export GEMINI_API_KEY=...     # optional; leave it out to skip Gemini
bash run.sh
```

The table is printed at the end and saved in `reports/comparison.md`. If the Gemini free tier stops the run, run the same command later and it continues.

## Data

- **Train (2,700), dev (135), Bitext test (135):** from the [Bitext customer support dataset](https://github.com/bitext/customer-support-llm-chatbot-training-dataset), licensed CDLA-Sharing-1.0. It is generated from templates. Tickets with the same words, ignoring order, case and punctuation, were removed before splitting.
- **Casual training tickets (270)** and **messy tests 1 and 2 (108 each):** short English and Hinglish messages, written with an AI assistant for this project. They are not real customer tickets, and no person has checked the labels yet.
- **Regional training tickets (324)** and **regional test (108):** Marathi and Tamil typed in English letters, also written with an AI assistant and not checked by a native speaker.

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

`prepare_data.py` builds the data, `train_encoder.py` trains DistilBERT, `train_lora.py` trains Qwen, `evaluate.py` scores one system, `compare.py` makes the table, `run_seeds.sh` and `seeds.py` repeat training over 5 seeds, `run_regional.sh` and `regional.py` add Marathi and Tamil, `ablation.py` tests which casual data helps, `multilingual.py` compares pretrained models, `why_tfidf.py` splits TF-IDF into its parts, `paper/` holds the paper, `site/` builds the live demo, and `tests/` holds 12 checks. The code was written with an AI coding assistant.
