# Explainable AI for Spam Detection: Implementation, Benchmarking, and Performance Optimization of ML-Based Email Filtering

A real-time, two-tiered machine learning email spam detection web application integrating **SHAP (SHapley Additive exPlanations)** for model interpretability and decision transparency. Developed as a final-year BSc (Hons) Cybersecurity undergraduate thesis.

---

## Overview

Traditional spam filters either rely on rigid rule-based heuristics or operate as opaque "black-box" classifiers that obscure why an email was flagged. This project addresses both performance and transparency by pairing a high-speed baseline classifier with a deep neural network escalation tier and token-level SHAP visual explanations inside an interactive Flask web interface.

---

## System Architecture

The inference pipeline uses a **two-tiered hybrid classification workflow**:

1. **Text Preprocessing & Feature Extraction:** Email text is cleaned and tokenized using **NLTK**, then vectorized via **TF-IDF** (trained with stratified train/test splitting on a corpus of **83,446** email records).
2. **Tier 1 — Fast Screening (Multinomial Naive Bayes):** Evaluates incoming emails with low latency to immediately classify high-confidence spam or ham messages.
3. **Tier 2 — Ambiguous Escalation (Multi-Layer Perceptron):** Messages falling within uncertain probability thresholds are escalated to a trained **MLP neural network** for deeper non-linear classification.
4. **Explainability Layer (SHAP):** Generates real-time feature attribution visualizations highlighting the exact tokens pushing a prediction toward **Spam** or **Ham**.

---

## Benchmark Performance

Evaluated on the stratified hold-out test set across **83,446** total email records:

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **98.10%** |
| **Precision** | **98.49%** |
| **Recall** | **97.89%** |
| **F1-Score** | **98.19%** |

---

## Tech Stack

- **Language:** Python
- **Web Framework:** Flask (with optional `pyngrok` tunneling for Colab/remote demos)
- **Machine Learning & NLP:** Scikit-Learn, NLTK, Pandas, NumPy
- **Explainable AI & Visualization:** SHAP, Matplotlib / Seaborn
- **Development Environment:** Google Colaboratory & Local Python Environment

---

## Project Structure

```text
├── app.py                  # Flask web application & real-time inference routes
├── models/                 # Serialized TF-IDF vectorizer, Multinomial NB, and MLP models
├── notebooks/              # Google Colab training, benchmarking, and SHAP evaluation notebooks
├── static/                 # CSS, client-side assets, and generated SHAP explanation plots
├── templates/              # HTML templates for the email classification UI
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation

