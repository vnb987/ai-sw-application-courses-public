# Week 11 — Transformer Machine Translation Lab

**Lecture theme:** The Transformer architecture — self-attention,
multi-head attention, and positional encoding — and why it replaced
RNN/LSTM-based sequence models for most sequence-to-sequence tasks.

## Project: LSTM vs. Transformer, Side by Side

This week's notebook is a hands-on lab rather than a from-scratch build:
you load a **real pretrained Transformer translation model** and compare
it against a small **from-scratch LSTM** you train yourself, both doing
the same job — English → Korean translation.

1. **Part 1 — LSTM vs. Transformer** — a 2-layer bidirectional-LSTM
   encoder/decoder with attention (trained from scratch in the notebook,
   on the same Tatoeba-based English-Korean data as Week 10) is compared
   against `facebook/nllb-200-distilled-600M` (Meta's NLLB-200, used in
   its English→Korean direction), a real pretrained Transformer, on 5
   example sentences — translation quality, parameter count, and
   GPU-synchronized inference latency.
2. **Part 2 — Encoder Self-Attention** — visualize every attention head
   of a chosen encoder layer as a grid of heatmaps, showing which source
   words each word "looks at."
3. **Part 3 — Decoder Cross-Attention** — the same idea for the
   decoder: which source words does the model attend to while generating
   each output word.
4. **Part 4 — Positional Encoding Ablation** — a forward hook zeroes out
   the encoder's positional encodings mid-inference (then removes itself,
   restoring normal behavior) so you can see, concretely, what a
   Transformer loses when it can no longer tell word order apart —
   including a word-order experiment and an optional encoder+decoder-both
   variant.

### A note on the LSTM baseline

The original lab spec called for a *pretrained* LSTM translation
checkpoint. After exhausting the realistic options (fairseq's pretrained
model zoo ships Transformer/ConvS2S models only, never LSTM; the
OpenNMT-py checkpoint that's sometimes cited for this uses a legacy
`torchtext` format that is not reliably loadable in a current
environment), the notebook instead trains a small LSTM from scratch in
Part 1 — the same scope as Week 10's GRU model, upgraded to a 2-layer
bidirectional LSTM. This keeps the comparison honest: it's a briefly
trained small model vs. a production-scale pretrained one, which is
itself part of the lesson.

### A heads-up on model loading

Loading the pretrained Transformer with the default attention backend
silently returns **empty** attention weights when you ask for
`output_attentions=True` (modern `transformers` defaults to a fused SDPA
kernel that doesn't expose per-head weights) — Part 0 explicitly loads
the model with `attn_implementation="eager"` to avoid this. If your
Colab run ever shows empty/missing attention plots after you change the
model-loading cell, check that this argument is still there.

### Why NLLB-200, not a Helsinki-NLP/OPUS-MT model

The notebook originally used `Helsinki-NLP/opus-mt-tc-big-en-ko`. On
closer testing it turned out to produce fluent-sounding but completely
input-independent Korean (e.g. "I love you." → "미국 92대 장군." — "US
92nd general.") — and this happened identically whether loaded with
`transformers` 5.20, pinned to the last stable 4.57.6, or called
through Hugging Face's own official `pipeline("translation", ...)`
with zero custom code. Since the checkpoint loaded correctly in every
other respect (right architecture, right parameter count, no warnings)
and the output was identical across completely different library
versions, the problem isn't the library version or our generation
code — it points at the checkpoint's published weights themselves
(most likely a broken cross-attention connection between encoder and
decoder). `facebook/nllb-200-distilled-600M`, tested the same way,
produces correct (if imperfect) Korean, so the notebook uses it
instead. Part 0 pins `transformers==4.57.6` simply because that's the
exact version this was verified against, not because of any version-
specific bug — if you need a newer `transformers` for something else,
it's worth re-testing translation quality before assuming it still
works.

## Open in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vnb987/ai-sw-application-courses/blob/main/week11-transformer-translation-lab/project.ipynb)

A GPU runtime (`Runtime > Change runtime type`) is recommended — Part 1
trains the LSTM from scratch inside the notebook.

## Open in Kaggle (if Colab GPUs are unavailable)

[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/vnb987/ai-sw-application-courses-public/blob/main/week11-transformer-translation-lab/project.ipynb)

Kaggle Notebooks give a free GPU (with a weekly quota) and are a good
fallback when Colab won't assign one. After it opens, turn on a GPU under
**Settings > Accelerator** before running. (This button points at the
public mirror of this repo, since Kaggle's importer can't reach a
private one — the content is identical.)
