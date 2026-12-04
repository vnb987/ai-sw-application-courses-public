# Week 7 — PyTorch Basics

**Lecture theme:** A full tour of the PyTorch workflow, end to end — from
tensors and autograd, through building your own architectures out of
`nn.Module` blocks, to saving, fine-tuning, transfer-learning, and exporting
a trained model.

## Project: From Tensors to a Deployable Model

This week is a single, long tutorial notebook rather than one project. It's
meant as a map of everything PyTorch can do before Week 8 and Week 9 go much
deeper into MLPs and CNNs specifically.

You'll:
- Learn what a `Tensor` is, watch `requires_grad=True` + `.backward()`
  compute a real gradient, and get comfortable reshaping tensors
  (`view`/`reshape`/`transpose`/`permute`/`contiguous`) — including the
  classic "use `.reshape(...)` instead" error and why it happens
- Fit a straight line (`y = w·x + b`) to noisy data using **nothing but
  autograd** — forward → loss → backward → update, by hand
- Build an MLP from scratch (your own weight/bias tensors, your own training
  loop) on a 2D non-linear classification dataset, and compare **Sigmoid vs.
  ReLU** activations across different depths/widths to see vanishing
  gradients in action
- Walk through PyTorch's core building blocks (`nn.Linear`, activation
  modules, `nn.Sequential`, `torch.optim`, plus a learning-rate
  **scheduler** and predefined **loss classes** like `nn.BCEWithLogitsLoss`)
  one at a time, then rebuild the same MLP with them in a fraction of the
  code — plus a look at `Conv2d`, `BatchNorm2d`/`Dropout`, `Softmax`,
  `Embedding`, and `MultiheadAttention`
- Combine those blocks into your own architecture — a CNN backbone feeding a
  Transformer encoder — and train it on real CIFAR-10 images
- Write your own `Dataset` subclass (`__len__`/`__getitem__`) instead of
  relying only on built-in ones, and confirm it plugs into `DataLoader` the
  same way
- Save a trained model and reload it, resume training from a checkpoint
  (fine-tuning), do a light transfer-learning pass with a pretrained
  ResNet18 (Week 9 covers feature-extraction vs. fine-tuning in much more
  depth), and export your model to **ONNX** for framework-independent
  inference
- See that the exact same `from_pretrained` → `.to(device)` → forward-pass
  pattern used for ResNet18 also works for a real LLM — load
  **Qwen2.5-1.5B-Instruct** (ungated, no Hugging Face login needed) and have
  an actual conversation with it (Week 13 goes much deeper into LLMs)

## Open in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vnb987/ai-sw-application-courses/blob/main/week07-pytorch-basics/project.ipynb)

A GPU runtime is recommended for the CIFAR-10, transfer-learning, and LLM
sections.

## Open in Kaggle (if Colab GPUs are unavailable)

[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/vnb987/ai-sw-application-courses-public/blob/main/week07-pytorch-basics/project.ipynb)

Kaggle Notebooks give a free GPU (with a weekly quota) and are a good
fallback when Colab won't assign one. After it opens, turn on a GPU under
**Settings > Accelerator** before running. (This button points at the
public mirror of this repo, since Kaggle's importer can't reach a
private one — the content is identical.)

## Try it yourself

Change the learning rate to see training diverge or crawl, add more noise to
the line-fitting data, extend the fit from a line to a quadratic, try a third
activation function (`torch.tanh`) in the decision-boundary comparison, or
unfreeze part of the pretrained ResNet18's backbone in the transfer-learning
section and see how much the trainable parameter count — and the result —
changes.
