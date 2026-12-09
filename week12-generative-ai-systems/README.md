# Week 12 — Modern Generative AI Systems: from GPT internals to GAN/Diffusion

**Lecture theme:** How a GPT-style decoder actually runs in production (quantization,
speculative decoding, RAG, LoRA, multi-modal, agentic AI), and how image generation
has evolved from GANs to diffusion models.

This week is a single **instructor-led demonstration notebook** with 11 parts,
meant to be run top to bottom in one sitting. It is not meant for students to
implement from scratch — run the pre-written cells and discuss what each
comparison shows. Every part downloads **public model weights/datasets only**
and runs all inference/training **locally inside the Colab/Kaggle runtime** —
no API keys, no paid services.

## Open in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vnb987/ai-sw-application-courses/blob/main/week12-generative-ai-systems/project.ipynb)

## Open in Kaggle (if Colab GPUs are unavailable)

[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/vnb987/ai-sw-application-courses-public/blob/main/week12-generative-ai-systems/project.ipynb)

## Part 1-3 — LLM Optimization

Loads `Qwen2.5-1.5B-Instruct` in three precisions (FP16/BF16, INT8, INT4) and
compares memory, latency, and — using a 100-problem **GSM8K** subset — actual
reasoning **accuracy**. Then demonstrates **speculative decoding** (a small
`Qwen2.5-0.5B` draft model + the 1.5B target model) and visualizes which draft
tokens get accepted vs. rejected.

## Part 4-8 — Building LLM Applications

Starts from the same base LLM with no extra knowledge, then extends it step by
step: a **RAG** pipeline (chunking → `sentence-transformers` embeddings → FAISS
retrieval → grounded answer), a **LoRA** fine-tuning run with `peft` (trainable
vs. total parameters, before/after responses), a small open **vision-language
model** answering questions about an image, and a minimal **tool-using agent**
(calculator + local document search) that decides for itself which tool to call.

## Part 9-11 — Generative Models: GAN to Diffusion

Trains a **DCGAN** and a simplified **DDPM** (diffusion model) on real CIFAR-10
photos (not MNIST digits) side by side, visualizing the generator/discriminator
tug-of-war, the forward noising process, and the reverse denoising process step
by step. An optional final section loads a small pretrained text-to-image
diffusion model (`stabilityai/sd-turbo`) to show what the same idea looks like at
production scale.

## Setup notes

- **GPU strongly recommended** (Colab: *Runtime → Change runtime type → T4
  GPU*). Part 1's INT8/INT4 quantization specifically requires a CUDA GPU
  (`bitsandbytes` has no CPU kernel for it) — without a GPU, that part is
  automatically skipped with an explanation instead of crashing.
- No sign-up, no API key, no Hugging Face login needed anywhere in this
  notebook — every model/dataset used is public.
- Cells between Part 3/4 and Part 8/9 explicitly free the previous section's
  GPU memory before loading the next model(s), so the whole notebook can run
  start to finish on a single free-tier GPU.
- Running Parts 1-11 end to end takes a while (several model downloads +
  several short training runs) — if you only have time for part of it in
  class, each `Part N-M` heading above is a natural place to stop/resume.

## Try it yourself

- Part 1-3: swap in a different model size and see how the quantization/speed
  trade-off changes.
- Part 4-8: add a third tool to the agent, or point the RAG pipeline at your
  own short document.
- Part 9-11: let the GAN/DDPM train for more epochs than the in-class demo and
  compare sample quality.
