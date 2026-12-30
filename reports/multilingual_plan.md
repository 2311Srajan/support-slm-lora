# Plan: does multilingual pretraining close the Marathi and Tamil gap?

Written before any of these models were trained.

**Why.** On Marathi and Tamil typed in English letters, TF-IDF beat LoRA on English DistilBERT by about 18 points. One possible reason is that DistilBERT was pretrained on English.

**Models.** The same LoRA setup on three pretrained models:

1. `distilbert-base-uncased`: English. Run again here so that all three use the same machines and package versions.
2. `distilbert-base-multilingual-cased`: the same design, pretrained on many languages.
3. `google/muril-base-cased`: pretrained on Indian languages, including text typed in English letters. It is also a larger model, so a win here could come from size as well as from pretraining.

**Fixed settings.** Rank 16, learning rate 1e-3, batch 16, 6 epochs, seeds 1 to 5, the same Bitext, casual and regional tickets. TF-IDF sees the same tickets.

**Main measure.** Accuracy on the 108 Marathi and Tamil test messages together, each model against TF-IDF, with a 95% bootstrap interval over messages.

**What would count as closing the gap.** The interval for model minus TF-IDF includes zero or lies above it.

**If a model does not train well.** If a model's mean dev accuracy after 6 epochs is below 95%, it is run once more with 15 epochs on the same seeds. Both results are reported. The dev set, not a test, decides this.

**Known limits.** An AI assistant wrote the messages. No native speaker has checked them. The regional test was already scored with English DistilBERT and TF-IDF, but no wording or setting is changed because of that.
