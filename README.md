# 🌍 TravelScope — Tourism Experience Analytics

TravelScope is a Tourism Analytics and Machine Learning project that explores visitor ratings, travel preferences, and attraction trends. It combines data preparation and exploratory data analysis in Jupyter Notebook with machine-learning prediction features in an interactive Streamlit dashboard.

**Project Type:** Data Analytics | Machine Learning | Streamlit  
**Dashboard:** TravelScope — Tourism Experience Analytics

## 🎥 Project Demo

Watch the TravelScope dashboard demonstration:

[▶ Watch TravelScope Demo](demo/TravelScope-Demo.mp4)

The demo showcases all four dashboard pages, including rating prediction, visit mode prediction, and attraction exploration.

## ✨ Project Highlights

- Load and combine tourism datasets into a master dataset.
- Perform data quality checks, missing-value analysis, duplicate checks, and relationship validation.
- Explore visitor ratings, visit modes, attraction popularity, and attraction categories.
- Predict attraction ratings using a trained machine-learning model.
- Predict likely visit modes using a trained classification model.
- Explore attractions through an interactive Streamlit dashboard.

## 📊 Dashboard Pages

1. **Overview** — High-level tourism metrics and exploratory charts.
2. **Rating Prediction** — Predicts an estimated attraction rating using the trained model.
3. **Visit Mode Prediction** — Predicts the likely visit mode using the trained classifier.
4. **Attraction Explorer** — Browse and explore attraction information.

## 🛠️ Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Plotly
- Streamlit
- Jupyter Notebook
- Joblib / Pickle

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
│   └── TravelScope-Demo.mp4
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

## 🚀 Getting Started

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

These files are required by the dashboard. Only share datasets and model artifacts that you are permitted to publish.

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

## 📈 Exploratory Analysis Snapshot

The completed analysis covered **52,930 transaction records**.

Key observations:

- Rating 5 was the most frequently given rating.
- Couples were the most common visit-mode group.
- Sacred Monkey Forest Sanctuary was the most frequently visited attraction.
- Water Parks had the highest average rating among attraction types.
- Business visitors had the highest average rating among visit modes.

These findings describe the analyzed dataset and should not be interpreted as conclusions about all tourism activity.

## ⚠️ Notes and Limitations

- Prediction quality depends on training data, preprocessing, selected features, and model evaluation.
- The dashboard requires the processed dataset and trained models at the specified paths.
- Pickled and Joblib model files should only be loaded from trusted sources.
- Python and Scikit-learn versions should be compatible with the training environment.
- Some dashboard design elements use online Unsplash images and Google Fonts.

## 🔮 Future Improvements

- Add model evaluation metrics and visualizations.
- Add automated tests for data processing and prediction inputs.
- Deploy the Streamlit dashboard online.
- Add a detailed data dictionary.
- Improve prediction performance with additional data and model tuning.

## 👩‍💻 Author

**Prachi**

GitHub: [PTarmale](https://github.com/PTarmale)

---

⭐ If you find this project useful, feel free to star the repository!
