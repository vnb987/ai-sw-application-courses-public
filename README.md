# AI SW Application — Weekly Project Set

A 16-week, hands-on introduction to AI/ML for first-year university students with **little or no prior AI background**. Each week pairs the lecture theme with a small, self-contained project so students immediately try the idea in code rather than only hearing about it.

- **Audience:** beginners — first-year students, minimal programming/math prerequisites
- **Language:** Python
- **Platform:** [Google Colab](https://colab.research.google.com/) — every notebook is self-contained (no local setup, no external data files) and runs top-to-bottom with `Runtime > Run all`
- **Format:** one `project.ipynb` per week plus a short `README.md` explaining the concept, the project, and stretch exercises

## How to use these notebooks

1. Open the week's `project.ipynb` on GitHub and click the **"Open in Colab"** badge at the top (or upload the file manually at [colab.research.google.com](https://colab.research.google.com/)).
2. Run cells top to bottom (`Runtime > Run all`). Any package that isn't preinstalled on Colab is installed by a `!pip install` cell at the top of that notebook.
3. Read the markdown explanations between code cells — they connect the code back to the week's lecture concept.
4. Try the **"Try it yourself"** exercises at the end of each notebook — this is where the real learning happens.

No local installation is required. If a student prefers to run notebooks locally instead, `requirements.txt` lists the packages used across all 16 weeks.

## Weekly plan

| Week | Lecture theme | Project | Key libraries |
|---|---|---|---|
| 0 | Orientation | [Course orientation](week00-orientation/) — how the course works, Colab/GitHub setup, expectations | — |
| 1 | Course intro & major Python AI libraries | [Student Exam Score Explorer](week01-python-ai-libraries/) — NumPy/pandas/matplotlib data analysis | numpy, pandas, matplotlib |
| 2 | Supervised learning I (k-NN, linear regression) | [Flower/Tumor Classifier, House Price Predictor & k-NN Regression](week02-supervised-learning-1/): k-NN on Iris, Breast Cancer & California Housing, then linear regression → Ridge/Lasso/RidgeCV/LassoCV on Mercedes-Benz Greener Manufacturing | scikit-learn |
| 3 | Supervised learning II (decision tree, ensembles, boosting) | [Tree Ensembles & Boosting Showdown](week03-supervised-learning-2/): decision tree → random forest → AdaBoost → GBM → XGBoost → LightGBM | scikit-learn, xgboost, lightgbm |
| 4 | Unsupervised learning I (dimensionality reduction, PCA) | [Visualizing Handwritten Digits with PCA](week04-unsupervised-learning-1-pca/) | scikit-learn, matplotlib |
| 5 | Unsupervised learning II (clustering, k-means) | [Customer Segmentation with K-Means](week05-unsupervised-learning-2-kmeans/) | scikit-learn |
| 6 | Data representation & model evaluation (encoding, feature engineering, cross-validation, metrics) | [Used Car Price Predictor & Breast Cancer Diagnosis Evaluator](week06-data-representation-and-evaluation/): Part 1 — encoding & feature engineering, then rigorous missing-value/outlier-handling method comparisons on real Wine Quality & MovieLens data; Part 2 — XGBoost with train/validation/test, CV-based hyperparameter tuning, confusion matrix, ROC/AUC | pandas, scikit-learn, xgboost |
| 7 | PyTorch basics (tensors, autograd, nn.Module) | [PyTorch Basics](week07-pytorch-basics/): tensors/autograd → MLP from scratch (Sigmoid vs. ReLU) → nn building blocks → CNN-Transformer hybrid on CIFAR-10 → save/fine-tune/transfer-learn/export to ONNX | torch, torchvision, onnx |
| 8 | Multi-Layer Perceptron (MLP) | [Seoul Bike Sharing Demand Prediction, then MNIST Classification](week08-pytorch-intro/): first neural net trained from scratch, comparing hidden-layer width & depth | torch, torchvision |
| 9 | Convolutional neural networks (CNN) | [CNN Hands-On Lab](week09-cnn-image-classification/): pretrained ResNet18 image classification → transfer learning (feature extraction vs. fine-tuning) on Oxford-IIIT Pet → object detection with YOLO | torch, torchvision, ultralytics |
| 10 | RNN, LSTM, GRU | [Image Captioning, Text-to-Speech & Translation](week10-rnn-lstm-gru/): CNN+LSTM image captioning, pretrained Tacotron2 TTS, GRU seq2seq+attention translation vs. Google Translate | torch, torchaudio, deep-translator |
| 11 | Transformers (self-attention, positional encoding) | [Transformer Machine Translation Lab](week11-transformer-translation-lab/): LSTM vs. pretrained Transformer, attention visualization, positional-encoding ablation | torch, transformers |
| 12 | Generative Pre-trained Transformer (GPT) internals & generative models | [Modern Generative AI Systems](week12-generative-ai-systems/): single 11-part instructor-led demo — LLM quantization + GSM8K accuracy + speculative decoding, then RAG + LoRA + multi-modal + agentic AI, then GAN → Diffusion on CIFAR-10 | transformers, bitsandbytes, peft, faiss, diffusers |
| 13 | LLMs & agentic AI | [Build a Local LLM Chatbot & Tool-Using Agent](week13-llm-agentic-ai/) | transformers |
| 14 | Reinforcement learning basics | [Teaching an Agent to Escape a Frozen Lake](week14-reinforcement-learning/): tabular Q-learning | gymnasium |
| 15 | **Final exam** (covers weeks 8–14) | [Exam info](week15-final-exam/) | — |

## Other tools

- [**Grade Hash Lookup**](grade-hash-lookup/): a small standalone notebook
  (not tied to any specific week) that turns a student's name + ID into a
  deterministic hash, so grades can be posted as "hash — score" instead of
  "name — score" without casually exposing everyone's scores to everyone.

## Notes for instructors

- Every non-exam notebook builds a small, complete, runnable project rather than isolated code snippets — the goal is an "aha, I can actually build this" moment each week, not library-reference coverage.
- Datasets are either scikit-learn/torchvision built-ins (no download needed beyond the library's own cache) or small datasets generated/embedded directly in the notebook, so nothing breaks due to a missing file or a dead link.
- Week 13 needs no API key or account — it runs a small open-source model (`Qwen2.5-1.5B-Instruct`) locally in Colab, free of charge. A Colab GPU runtime makes it noticeably faster but isn't required.
- Weeks 8–14 assume Colab's free GPU is *not* required — everything trains in well under a minute or two on CPU — but enabling a Colab GPU runtime (`Runtime > Change runtime type`) will make weeks 8–12 faster.
