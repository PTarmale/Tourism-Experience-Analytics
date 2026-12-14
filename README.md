# 🌍 TravelScope — Tourism Experience Analytics

**TravelScope** is a Tourism Analytics and Machine Learning project that explores visitor ratings, travel preferences, and attraction trends. It combines data preparation and exploratory data analysis in Jupyter Notebook with machine-learning prediction features in an interactive Streamlit dashboard.

**Project Type:** Data Analytics | Machine Learning | Streamlit  
**Dashboard:** TravelScope — Tourism Experience Analytics

---

## 🎥 Project Demo

Download the complete screen recording of the TravelScope dashboard:

[### [📥 Download TravelScope Dashboard Demo (ZIP)](demo/TravelScope-Demo.zip)](https://github.com/PTarmale/Tourism-Experience-Analytics/blob/main/Screen%20Recording%202026-12-14%20184346.zip)

The demonstration covers all four dashboard pages:

- Dashboard Overview
- Rating Prediction
- Visit Mode Prediction
- Attraction Explorer

---

## ✨ Project Highlights

- Load and combine tourism datasets into a master dataset.
- Perform data quality checks, missing-value analysis, duplicate checks, and relationship validation.
- Explore visitor ratings, visit modes, attraction popularity, and attraction categories.
- Predict attraction ratings using a trained machine-learning model.
- Predict likely visit modes using a trained classification model.
- Explore attractions through an interactive Streamlit dashboard.

---

## 📊 Dashboard Pages

### 1. Overview
Displays high-level tourism metrics, visitor insights, and exploratory charts.

### 2. Rating Prediction
Predicts an estimated attraction rating using the trained machine-learning model.

### 3. Visit Mode Prediction
Predicts the likely visit mode using the trained classification model.

### 4. Attraction Explorer
Allows users to browse and explore attraction information.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Plotly | Interactive visualizations |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Data analysis and model development |
| Joblib / Pickle | Model serialization |

---

## 📁 Repository Structure

```text
Tourism-Experience-Analytics/
│
├── Labmentix2.ipynb
├── L2-app.py
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── demo/
│   └── TravelScope-Demo.zip
│
├── screenshots/
│
├── data/
│   └── processed/
│       └── tourism_master_dataset.csv
│
└── models/
    ├── rating_prediction_model.pkl
    └── visit_mode_classification_model.pkl
```

---

## 🚀 Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/PTarmale/Tourism-Experience-Analytics.git
cd Tourism-Experience-Analytics
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add Dataset and Trained Models

Make sure the following files are available:

```text
data/processed/tourism_master_dataset.csv
models/rating_prediction_model.pkl
models/visit_mode_classification_model.pkl
```

These files are required by the dashboard. Only publish datasets and model artifacts that you are permitted to share.

### 5. Run the Streamlit Dashboard

```bash
python -m streamlit run L2-app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

### 6. Open the Jupyter Notebook

```bash
jupyter notebook Labmentix2.ipynb
```

If Jupyter is not installed:

```bash
pip install notebook
```

---

## 📈 Exploratory Data Analysis

The completed analysis covered **52,930 transaction records**.

Some important findings:

- Rating 5 was the most frequently given rating.
- Couples were the most common visit-mode group.
- Sacred Monkey Forest Sanctuary was the most frequently visited attraction.
- Water Parks had the highest average rating among attraction types.
- Business visitors had the highest average rating among visit modes.

These findings describe the analyzed dataset and should not be interpreted as conclusions about all tourism activity.

---

## 🤖 Machine Learning Features

**Rating Prediction**
- Uses a trained machine-learning model.
- Estimates attraction ratings from selected input features.

**Visit Mode Classification**
- Uses a trained classification model.
- Predicts the likely visitor mode based on selected trip details.

Prediction quality depends on the training data, preprocessing, selected features, and model evaluation.

---

## ⚠️ Notes and Limitations

- The dashboard requires the processed dataset and trained models at the specified paths.
- Pickled and Joblib model files should only be loaded from trusted sources.
- Python and Scikit-learn versions should be compatible with the training environment.
- Some dashboard design elements use online Unsplash images and Google Fonts.
- Large files may require Git LFS or an appropriate external hosting service.

---

## 🔮 Future Improvements

- Add more model evaluation metrics and visualizations.
- Add automated tests for data processing and prediction inputs.
- Deploy the Streamlit dashboard online.
- Add a detailed data dictionary.
- Improve prediction performance with additional data and model tuning.

---

## 👩‍💻 Author

**Prachi**

GitHub: [PTarmale](https://github.com/PTarmale)

---

⭐ If you find this project useful, feel free to star the repository!
