# 🍂 DateFruit-XAI

### Date Fruit Classification using Machine Learning & Explainable AI

A machine learning project that classifies different date fruit varieties using **shape, color, and texture features** extracted from fruit images.

The project also uses **ensemble models** and **SHAP** to understand which features influence the predictions.

---

## 🔍 What does this project do?

```text
Date Fruit Image
       ↓
Image Preprocessing
       ↓
Fruit Segmentation
       ↓
Feature Extraction
       ↓
Shape + Color + Texture
       ↓
Feature Selection
       ↓
ML Models
       ↓
Model Comparison
       ↓
SHAP Explainability
```

---

## 🛠️ What we implemented

### 1. Image Processing

The fruit images go through:

- Grayscale conversion
- Gaussian blur
- Thresholding
- Fruit segmentation

### 2. Feature Extraction

We extract three types of features:

- 🔷 **Shape**
- 🎨 **Color**
- 🧩 **Texture**

These features are combined into a CSV dataset for machine learning.

### 3. Machine Learning

Different models were trained and compared, including:

- Logistic Regression
- KNN
- Decision Tree
- SVM
- Random Forest
- XGBoost
- LightGBM
- Voting Classifier
- Stacking Classifier

### 4. Explainable AI

**SHAP** is used to understand:

- Which features are most important
- How features affect predictions
- What the model is learning from the images

---

## 📊 Results

### 🏆 Best Accuracy

**Logistic Regression — 99.04%**

**SVM — 99.04%**

The extracted shape, color, and texture features were highly informative, allowing even simple models to perform extremely well.

### ⚡ Most Efficient

**Logistic Regression**

- Accuracy: **99.04%**
- Training time: **0.033 seconds**

So, Logistic Regression gave us the best combination of **accuracy + speed**.

### 🤝 Ensemble Models

Stacking, Random Forest, XGBoost, and LightGBM also performed strongly, with approximately **98–99% accuracy**.

However, their additional complexity gave only a small improvement compared with the simpler models.

---

## 💡 Key Takeaway

> **Better features can matter more than a more complicated model.**

In this project, carefully extracted visual features allowed traditional ML models to achieve excellent results without relying on a deep neural network.

SHAP then helped us look beyond accuracy and understand **why the models make their predictions**.

---

## 📁 Project Structure

```text
DateFruitVision-XAI/
│
├── data/
│   ├── raw/
│   │   └── Date Fruit/
│   └── processed/
│       └── datefruit_features.csv
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   └── 02_classification_pipeline.ipynb
│
├── src/
│   └── feature_extraction.py
│
├── models/
│   ├── label_encoder.pkl
│   ├── scaler.pkl
│   ├── selected_features.pkl
│   ├── soft_voting_model.pkl
│   └── stacking_model.pkl
│
├── results/
│   ├── model_comparison_results.csv
│   └── shap_feature_importance.csv
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 🚀 Getting Started

### Clone the repository

```bash
git clone <repository-url>
cd DateFruitVision-XAI
```

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate it

**Windows**

```bash
.venv\Scripts\activate
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the notebooks

Start Jupyter:

```bash
jupyter notebook
```

Then explore:

```text
notebooks/
├── 01_dataset_exploration.ipynb
└── 02_classification_pipeline.ipynb
```

## 👩‍💻 About

**DateFruitVision-XAI** was developed as a Machine Learning project to explore how image-based feature engineering, traditional ML, ensemble learning, and explainable AI can work together for fruit classification.

**Built with:** Python · OpenCV · Scikit-learn · XGBoost · LightGBM · SHAP · Pandas
