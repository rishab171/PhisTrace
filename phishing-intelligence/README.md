# 🛡 Phishing / Social Engineering Campaign Fingerprinting & Matcher

**Track C | Cybersecurity × NLP × Machine Learning**

---

## 📌 Project Overview

A full phishing intelligence system that goes beyond binary classification. It detects phishing emails, identifies social engineering tactics, categorizes emails into campaign types, and matches new emails against a known phishing corpus using cosine similarity.

---

## 🗂 Project Structure

```
phishing_project/
├── dashboard.py           ← Interactive CLI dashboard (main entry point)
├── requirements.txt       ← Dependencies
├── README.md              ← This file
└── src/
    └── pipeline.py        ← Full ML pipeline (all 6 phases)
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Interactive Dashboard

```bash
python dashboard.py
```

The dashboard will:
- Auto-generate the synthetic dataset
- Run all preprocessing, feature engineering, and modeling
- Present a menu to explore results and classify new emails

---

## 🔍 Dashboard Menu Options

| Option | Description |
|--------|-------------|
| **[1]** | Dataset Overview & EDA statistics |
| **[2]** | Model results, statistical comparison, error analysis |
| **[3]** | Sample predictions on 6 test emails |
| **[4]** | Classify a new email interactively |
| **[5]** | Exit |

---

## 🧠 What the System Does (All 6 Phases)

### Phase 1 — Data Generation / Ingestion
- Synthetic dataset of 1,500 emails (800 phishing, 700 legitimate)
- Multi-template phishing patterns (6 campaign types)
- Realistic sender domains and variations

### Phase 2 — Cleaning & Feature Engineering (Tri-Layer)
| Layer | Features |
|-------|----------|
| **Textual** | clean_text, urgency_score, fear_score, trust_score, reward_score, action_score |
| **Structural** | email_length, word_count, link_count |
| **Metadata** | sender, domain, source |

### Phase 3 — Weak Campaign Labeling
Keyword-based rules classify phishing into 6 campaign types:
- `credential_harvest` — verify, login, password
- `payment_scam` — invoice, wire, transfer
- `bec_impersonation` — CEO, CFO, confidential
- `lottery_scam` — winner, prize, lottery
- `malware_delivery` — attachment, PDF, download
- `general_phishing` — fallback

### Phase 4 — Social Engineering Tactic Analysis (5 Dimensions)
Scores each email on: Urgency, Fear, Trust, Reward, Action Pressure

### Phase 5 — Modeling & Statistical Experiments
- Models: Logistic Regression, Linear SVM, Random Forest (TF-IDF)
- Experiment A: Text only
- Experiment B: Text + Metadata features
- Statistical test: 5-fold cross-validation + t-test (p < 0.05)
- Error Analysis: FP/FN breakdown, short-email failure patterns

### Phase 6 — Campaign Similarity Matcher (USP 🔥)
- TF-IDF vectorized phishing corpus index
- Cosine similarity retrieval — top-K matching
- Identify which known campaign a new email resembles

---

## 📊 Expected Results

| Model | F1 Score | Accuracy |
|-------|----------|----------|
| Logistic Regression | ~0.98–1.0 | ~0.98–1.0 |
| Linear SVM | ~0.98–1.0 | ~0.98–1.0 |
| Random Forest | ~0.97–1.0 | ~0.97–1.0 |

*(High scores expected on synthetic dataset — real-world data will show ~0.92–0.97)*

---

## 🔬 Use Your Own Data

Replace the `generate_synthetic_dataset()` call in `pipeline.py` with:

```python
df = pd.read_csv("your_data.csv")
# Must have columns: email_text, label (0/1)
```

---

## 📦 Dependencies

- `scikit-learn` — ML models, TF-IDF, evaluation
- `pandas` / `numpy` — data handling
- `scipy` — statistical testing
- `rich` — pretty CLI output (optional, falls back gracefully)
