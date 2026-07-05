# 🛡️ MemeSentinel — NLP Meme Classifier

> A multimodal NLP system for detecting and classifying anti-LGBT memes across English, Hindi, and Chinese using CLIP-based vision-language models. Two model variants are trained and compared through dedicated Jupyter notebooks.

---

## 📁 Repository Structure

```
MemeSentinel-NLP-Task/
├── meme_classifier_model1.ipynb   # CLIP + Gated Fusion baseline training
├── meme_classifier_model2.ipynb   # CLIP + K-Fold CV with Focal Loss training
├── meme_classifier_test1.ipynb    # Evaluation & testing for Model 1
└── meme_classifier_test2.ipynb    # Evaluation & testing for Model 2
```

---

## 🎯 Project Overview

**MemeSentinel** is a multimodal meme classification system that detects anti-LGBT hate speech in memes across three languages — **English, Hindi, and Chinese**. Each meme image is processed using OCR (EasyOCR) to extract embedded text, which is then fused with visual features using OpenAI's CLIP model to predict one of three labels:

| Label | Meaning |
|---|---|
| `Non_Anti_LGBT` | Benign / not hateful |
| `Homophobic` | Targets the LGBTQ+ community |
| `Transphobic` | Targets transgender individuals |

The project implements and compares **two training strategies** built on the same CLIP + Gated Fusion architecture.

---

## 🔬 Model Comparison

Both models share the same base architecture — `openai/clip-vit-base-patch32` with a custom Gated Fusion head — but differ significantly in their **training strategy, loss function, augmentation strength, and evaluation methodology**.

### Architecture (Shared)

```
Meme Image ──► CLIP Vision Encoder ──► Image Embedding ─┐
                                                          ├──► Gated Fusion ──► MLP Classifier ──► Label
OCR Text   ──► CLIP Text Encoder   ──► Text Embedding  ──┘
```

The **Gated Fusion** module learns to weight the image and text embeddings dynamically:
```
gate      = sigmoid(Linear([img, txt]))
transform = tanh(Linear([img, txt]))
output    = gate * transform + (1 - gate) * img
```

The classifier head is a 3-layer MLP with LayerNorm, GELU activations, and Dropout.

---

### 📌 Model 1 — Baseline with Single Train/Val Split

**Notebook:** `meme_classifier_model1.ipynb`

The first approach uses a straightforward train/validation split (85/15) with gradient accumulation and cosine learning rate scheduling.

**Key characteristics:**

| Aspect | Detail |
|---|---|
| **Validation Strategy** | Single stratified 85/15 train/val split |
| **Loss Function** | Label Smoothing Cross-Entropy (`smoothing=0.1`) |
| **Image Augmentation** | RandomHorizontalFlip, RandomRotation(5°), ColorJitter(0.2) |
| **Mixup Alpha** | 0.2 (applied with 50% probability per batch) |
| **Dropout** | 0.3 |
| **Epochs** | 20 |
| **Learning Rate** | 2e-5 (CLIP backbone gets 10× lower LR: 2e-6) |
| **Warmup Ratio** | 10% of total steps |
| **Weight Decay** | 0.01 |
| **Batch Size** | 8 (effective 16 with grad accumulation steps=2) |
| **Optimizer** | AdamW with layerwise LR (lower for CLIP, higher for fusion/head) |
| **Scheduler** | Cosine schedule with warmup |
| **Early Stopping** | Patience = 5 epochs on val macro F1 |
| **Class Weighting** | Inverse-frequency class weights on loss |
| **OCR** | EasyOCR (language-specific: en / hi+en / ch_sim+en) |
| **Test-Time Augmentation** | Enabled (3 TTA transforms) |

**Outputs saved:**
- `best_model.pt` — best checkpoint by val F1
- `validation_predictions.csv` — per-sample predictions
- `training_metadata.json` — full training config and history

---

### 📌 Model 2 — K-Fold Cross-Validation with Focal Loss

**Notebook:** `meme_classifier_model2.ipynb`

The second approach replaces the single split with **5-fold stratified cross-validation** and swaps Label Smoothing for **Focal Loss** to better handle class imbalance. It also uses stronger augmentation and tracks balanced accuracy alongside macro F1.

**Key characteristics:**

| Aspect | Detail |
|---|---|
| **Validation Strategy** | 5-Fold Stratified Cross-Validation (`StratifiedKFold`, `random_state=42`) |
| **Loss Function** | Focal Loss (`alpha=0.25`, `gamma=2.0`) — focuses on hard, misclassified examples |
| **Image Augmentation** | RandomHorizontalFlip, RandomRotation(10°), ColorJitter(0.3), RandomAffine(translate=0.1) |
| **Mixup Alpha** | 0.3 (always applied every batch) |
| **Dropout** | 0.4 |
| **Epochs** | 25 |
| **Learning Rate** | 1e-5 |
| **Warmup Ratio** | 15% of total steps |
| **Weight Decay** | 0.02 |
| **Batch Size** | 8 (effective 16 with grad accumulation steps=2) |
| **Optimizer** | AdamW |
| **Scheduler** | Cosine schedule with warmup |
| **Early Stopping** | Patience = 5, `min_delta=0.001` |
| **Class Weighting** | Per-fold inverse-frequency class weights |
| **Extra Metric** | `balanced_accuracy_score` tracked per fold |

**Outputs saved per fold:**
- `best_model_fold{1-5}.pth` — best checkpoint per fold
- `fold{1-5}_results.json` — detailed per-fold metrics
- `kfold_aggregate_results.json` — mean ± std across all folds
- `performance_comparison.png` — boxplot of accuracy / balanced accuracy / macro F1
- `confusion_matrices.png` — normalized confusion matrix for each fold
- `results_summary.csv` — final comparison table

---

### ⚖️ Side-by-Side Differences

| Feature | Model 1 | Model 2 |
|---|---|---|
| **Validation** | Single 85/15 split | 5-Fold Stratified CV |
| **Loss** | Label Smoothing CE (`smoothing=0.1`) | Focal Loss (`γ=2.0, α=0.25`) |
| **Augmentation strength** | Moderate | Stronger (+ RandomAffine) |
| **Mixup alpha** | 0.2 (50% probability) | 0.3 (always on) |
| **Dropout** | 0.3 | 0.4 |
| **Learning Rate** | 2e-5 (layerwise) | 1e-5 (uniform) |
| **Epochs** | 20 | 25 |
| **Warmup** | 10% | 15% |
| **Weight Decay** | 0.01 | 0.02 |
| **Extra metric** | — | Balanced Accuracy |
| **Model checkpoints** | 1 best model | 5 (one per fold) |
| **Imbalance strategy** | Class weights + label smoothing | Class weights + Focal Loss |
| **TTA** | ✅ Enabled (3 transforms) | ❌ Not used |

**When to prefer which:**
- **Model 1** is faster to run and produces a single deployable checkpoint. Good for quick experiments and prototyping.
- **Model 2** gives a more statistically reliable estimate of generalisation performance via cross-validation, and is better suited for imbalanced class distributions thanks to Focal Loss. Use it when you want confidence in your reported metrics or plan to ensemble predictions from all 5 folds.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Google Colab (recommended — notebooks mount from Google Drive) or local Jupyter with GPU
- CUDA-capable GPU (strongly recommended for CLIP fine-tuning)

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/spinola103/MemeSentinel-NLP-Task.git
   cd MemeSentinel-NLP-Task
   ```

2. **Install dependencies**

   ```bash
   pip install torch torchvision transformers accelerate easyocr \
               scikit-learn pandas numpy openpyxl matplotlib seaborn jupyter
   ```

3. **Set your data path**

   Both notebooks expect data at:
   ```
   /content/drive/MyDrive/NLP_PROJECT/
   ├── English_Train_images/
   ├── English_Train_labels.xlsx
   ├── Hindi_Train_images/
   ├── Hindi_Train_labels.xlsx
   ├── Chinese_Train_images/
   └── Chinese_Train_labels.xlsx
   ```
   Update the `BASE` variable in the config cell if your path differs.

4. **Run notebooks in order**

   - For Model 1: `meme_classifier_model1.ipynb` → `meme_classifier_test1.ipynb`
   - For Model 2: `meme_classifier_model2.ipynb` → `meme_classifier_test2.ipynb`

---

## 📊 Evaluation Metrics

Both models report:

- **Macro F1 Score** — primary metric; equal weight per class regardless of support
- **Per-class F1** — breakdown for `Non_Anti_LGBT`, `Homophobic`, `Transphobic`
- **Confusion Matrix** — visualised as heatmap
- **Classification Report** — precision, recall, F1 per class

Model 2 additionally reports:
- **Balanced Accuracy** — average per-class recall; better for imbalanced data
- **Mean ± Std across 5 folds** — statistical reliability of results

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `transformers` | CLIP model (`openai/clip-vit-base-patch32`) |
| `torch` / `torchvision` | Training, augmentation |
| `easyocr` | Multilingual OCR (en / hi / zh) |
| `scikit-learn` | Metrics, stratified splitting, label encoding |
| `openpyxl` | Reading label Excel files |
| `pandas` / `numpy` | Data handling |
| `matplotlib` / `seaborn` | Training curves, confusion matrices |

---

## 📌 Notes

- Both notebooks are designed to run on **Google Colab** with Drive mounted. For local use, replace the `drive.mount` call and update `BASE` to your local dataset path.
- OCR initialisation can take a few minutes on first run as EasyOCR downloads language models.
- Model 2 trains 5 separate models (one per fold) — expect roughly 5× the compute time of Model 1.

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is open source. Add a `LICENSE` file to specify usage terms.

---

*Built as part of an NLP classification task exploring multimodal hate speech detection in memes.*
