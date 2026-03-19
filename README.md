# Relation Extraction on the New York Times Corpus

This project builds and compares two models for Relation Extraction (RE) using the New York Times corpus across 24 relation classes:

1. **SVM with TF-IDF features** — fast, interpretable baseline
2. **Entity-aware RoBERTa** — fine-tuned transformer with entity marker injection

---

## Overview

| Model | Approach | Test Accuracy |
|---|---|---|
| SVM + TF-IDF | Bag-of-words features | ~50–55% |
| RoBERTa (baseline) | CLS token only | ~62% |
| RoBERTa (entity-aware) | CLS + entity position heads | ~76–92% |

The improved RoBERTa model inserts `<e1>`, `</e1>`, `<e2>`, `</e2>` markers around the two entities in each sentence, then concatenates the hidden states at the CLS token and both entity positions (3×768 = 2304 dims) before classification. This tells the model *which* entities the relation is about, rather than inferring it from context alone.

---

## Repository Structure

```
Relation-Extraction-on-the-New-York-Times-Corpus/
├── SVM_TextMining.ipynb          # TF-IDF + SVM training notebook
├── Roberta_TextMining.ipynb      # Entity-aware RoBERTa training notebook
├── inference_svm.py              # SVM inference script
├── inference_roberta.py          # RoBERTa inference script
├── models/
│   ├── svm_text_classifier.pth
│   ├── tfidf_vectorizer.pkl
│   ├── label_encoder.pkl         # shared by both models
│   └── relationship_extraction_model.pth
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Model Setup

Create a folder named `models/` and place the following files inside it.

### SVM files
- `svm_text_classifier.pth`
- `tfidf_vectorizer.pkl`
- `label_encoder.pkl`

### RoBERTa files
- `relationship_extraction_model.pth`
- `label_encoder.pkl`

**RoBERTa model weights download:**
https://drive.google.com/file/d/1Fn9BPoTrG7nn1GPISTiZt-Lfz3xBHp21/view?usp=sharing

---

## Running Inference

### SVM

```bash
python inference_svm.py
```

Enter any sentence when prompted. The predicted relation label is displayed.

### RoBERTa

```bash
python inference_roberta.py
```

You will be prompted for:
1. The full sentence
2. The first entity text (`em1`)
3. The second entity text (`em2`)

Example:
```
Sentence : Paris is the capital of France.
Entity 1 : Paris
Entity 2 : France
Predicted relation: /location/country/capital
```

---

## Reproducing Training (Optional)

The New York Times dataset is required only for training, not inference.

- Open `SVM_TextMining.ipynb` to retrain the TF-IDF + SVM baseline.
- Open `Roberta_TextMining.ipynb` to fine-tune the entity-aware RoBERTa model.

### RoBERTa training highlights
- Entity markers (`<e1>`, `</e1>`, `<e2>`, `</e2>`) injected into input text
- Classification head: CLS + `<e1>` + `<e2>` hidden states (2304 dims)
- 10 epochs with 6% linear warmup
- Focal Loss (γ=2) + label smoothing (0.1) to handle class imbalance
- Early stopping (patience=3) with best-checkpoint restore

---

## Notes

- The New York Times dataset is not included in this repository.
- Inference does not require the dataset.
- Both inference scripts automatically use GPU if available, otherwise CPU.
