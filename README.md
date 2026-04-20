# 🌿 AgroSense — Irrigation Need Predictor

**An end-to-end machine learning pipeline that predicts crop irrigation need — High, Medium, or Low — from 19 agronomic parameters using a GPU-accelerated CatBoost classifier and a custom-styled Streamlit web app.**

---

## 🎯 Problem Statement

Inefficient irrigation is one of the largest sources of water waste in modern agriculture. Farmers often irrigate on fixed schedules regardless of actual soil and weather conditions — leading to overwatering, crop disease, and wasted resources.

**AgroSense** solves this by combining soil, climate, crop, and field data into a single prediction: does this field need **High**, **Medium**, or **Low** irrigation right now?

---

## ✨ Features

- 🤖 **GPU-trained CatBoost** multiclass classifier (5 000 iterations, depth 8)
- 🧪 **5 engineered features** derived from domain agronomic knowledge
- 🎨 **Custom dark-themed Streamlit UI** with sliders for numeric inputs and dropdowns for categories
- 📊 **Confidence breakdown** — probability bars for all three classes per prediction
- 🔬 **Live derived indicators** — Evaporation Index, Effective Water, Water Deficit shown after each prediction
- 📂 **Batch prediction tab** — upload any CSV, get predictions + distribution chart + downloadable results
- 💾 **Portable model artifacts** — `.cbm` + `LabelEncoder` + `model_meta.json` for easy deployment

---

## 📦 Dataset
```
| Property                       | Value                     |
|--------------------------------|---------------------------|
| Source                         | Kaggle Competition        |
| Train rows                     | 630 000                   |
| Test rows                      | ~270 000                  |
| Numeric features               | 11                        |
| Categorical features           | 8                         |
| Target classes                 | `High` · `Medium` · `Low` |
```
**Raw features:**
```
| Category   | Features                                                                             |
|------------|--------------------------------------------------------------------------------------|
| Soil       | `Soil_Type`, `Soil_pH`, `Soil_Moisture`, `Organic_Carbon`, `Electrical_Conductivity` |
| Climate    | `Temperature_C`, `Humidity`, `Rainfall_mm`, `Sunlight_Hours`, `Wind_Speed_kmh`       |
| Crop       | `Crop_Type`, `Crop_Growth_Stage`, `Season`                                           |
| Field      | `Field_Area_hectare`, `Region`, `Mulching_Used`                                      |
| Irrigation | `Irrigation_Type`, `Water_Source`, `Previous_Irrigation_mm`                          |
```
---

## 🧠 Model Architecture

### Feature Engineering

Five domain-informed features are computed before training:

```python
Evaporation_Index = 0.4×Temp + 0.3×Sunlight + 0.2×Wind − 0.3×Humidity
Effective_Water   = Rainfall + Soil_Moisture + Previous_Irrigation_mm
Water_Deficit     = Evaporation_Index − Effective_Water
Heat_Index        = Temperature × (1 − Humidity/100)
Field_Impact      = Field_Area × Evaporation_Index
```

### CatBoost Hyperparameters

```python
CatBoostClassifier(
    iterations    = 5000,
    depth         = 8,
    learning_rate = 0.03,
    loss_function = "MultiClass",
    eval_metric   = "Accuracy",   # TotalF1 produces NaN on GPU
    l2_leaf_reg   = 3,
    task_type     = "GPU",
    devices       = "0",
    random_seed   = 42,
)
```

> **Why GPU?** Training on Kaggle's T4 GPU reduces wall-clock time from ~5 hours (CPU) to ~35 minutes — a ~8–9× speedup on 630K rows.

> **Why not `TotalF1` on GPU?** CatBoost's `TotalF1` eval metric returns `NaN` values during multiclass GPU training (known upstream issue). `Accuracy` is used instead for monitoring; final classification report still reports full F1 per class.

---

## 🚀 Setup

### 1. Clone

```bash
git clone https://github.com/GauravRawat9/Agro-Sense-Irrigation-AI.git
cd agrosense-irrigation-ai
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt`:
```
catboost>=1.2
streamlit>=1.30
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
```

### 3. Add model artifacts

Download from your Kaggle output (after running `train.py`):

```
agrosense-irrigation-ai/
├── catboost_irrigation_model.cbm   ← trained model
├── label_encoder.pkl               ← class decoder
├── model_meta.json                 ← feature & column metadata
└── app.py
```

---

## 💻 Usage

### Train (run on Kaggle with GPU T4)

```bash
# On Kaggle: Settings → Accelerator → GPU T4 x2
# Then run catboost_gpu_train.py as a notebook cell
```

Outputs saved to `/kaggle/working/`:
- `catboost_irrigation_model.cbm`
- `label_encoder.pkl`
- `model_meta.json`
- `submission.csv`

### Run the Streamlit app locally

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`

### Batch prediction (CSV)

1. Open the **Batch CSV Prediction** tab in the app
2. Upload your CSV (same schema as training data, no `Irrigation_Need` column)
3. Click **Run Batch Prediction**
4. Download results as `irrigation_predictions.csv`

Submission format:
```
id,Irrigation_Need
630000,Low
630001,High
630002,Medium
```

---

## 🖥️ App Preview

### Single Field Analysis
- 4 input sections: **Climate · Soil · Crop · Irrigation & Field**
- Numeric parameters → **interactive sliders** with live value display
- Categorical parameters → **styled dropdowns**
- Result: glowing color-coded banner + probability bars + derived indicators

### Batch CSV Upload
- Upload any CSV → instant predictions for all rows
- Distribution cards (count + % per class)
- Preview table + one-click CSV download

---

## 📁 Project Structure

```
agrosense-irrigation-ai/
│
├── catboost_gpu_train.py          # Full training pipeline (run on Kaggle)
├── app.py                         # Streamlit web UI
├── requirements.txt
│
├── artifacts/                     # Downloaded from Kaggle after training
│   ├── catboost_irrigation_model.cbm
│   ├── label_encoder.pkl
│   └── model_meta.json
│
└── README.md
```

---

## 📊 Results
```
| Metric                 | Value                     |
|------------------------|---------------------------|
| Model                  | CatBoostClassifier        |
| Training rows          | 567 000 (90% split)       |
| Validation rows        | 63 000 (10% split)        |
| Eval metric            | Accuracy (GPU-compatible) |
| Iterations             | 5 000                     |
| Training time (CPU)    | ~5 hours                  |
| Training time (GPU T4) | ~35 minutes               |
```
---

## 🛠️ Tech Stack
```
| Tool               | Role                                                        |
|--------------------|-------------------------------------------------------------|
| **CatBoost**       | Gradient boosted classifier with native categorical support |
| **scikit-learn**   | LabelEncoder, train/test split, evaluation metrics          |
| **Streamlit**      | Interactive web UI                                          |
| **Pandas / NumPy** | Data wrangling and feature engineering                      |
| **Kaggle GPU**     | T4 GPU accelerated training environment                     |
```

<div align="center">
<sub>Built with 🌱 for smarter, water-efficient farming</sub>
</div>
