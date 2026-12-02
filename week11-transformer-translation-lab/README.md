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
   against `Helsinki-NLP/opus-mt-tc-big-en-ko`, a real pretrained
   MarianMT Transformer, on 5 example sentences — translation quality,
   parameter count, and GPU-synchronized inference latency.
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

Loading `Helsinki-NLP/opus-mt-tc-big-en-ko` with the default attention
backend silently returns **empty** attention weights when you ask for
`output_attentions=True` (modern `transformers` defaults to a fused SDPA
kernel that doesn't expose per-head weights) — Part 0 explicitly loads
the model with `attn_implementation="eager"` to avoid this. If your
Colab run ever shows empty/missing attention plots after you change the
model-loading cell, check that this argument is still there.

### A heads-up on the `transformers` version

`transformers` 5.x made sweeping changes to how it handles translation
models (it removed the dedicated `"translation"` pipeline task
entirely). With that version, the pretrained Transformer loads
correctly (right architecture, right parameter count, no errors) but
produces garbled, unrelated-to-the-input output — the checkpoint itself
is fine, something changed under the hood in how `generate()` drives an
encoder-decoder model like this one. Part 0's setup cell pins
`transformers==4.57.6` (the last stable pre-5.x release) to avoid this.
If you ever see nonsense translations again, check `transformers.__version__`
first — Kaggle/Colab sometimes have a newer version pre-installed that
`pip install` won't downgrade until you restart the runtime.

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
