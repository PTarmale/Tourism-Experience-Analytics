# TravelScope — Tourism Experience Analytics

TravelScope is a tourism analytics project that explores visitor ratings, travel preferences, and attraction trends. It combines data preparation and exploratory data analysis in a Jupyter Notebook with machine-learning prediction features in an interactive Streamlit dashboard.

> **Project type:** Data Analytics + Machine Learning + Streamlit  
> **Dashboard:** TravelScope — Tourism Experience Analytics

## Project highlights

- Load and combine tourism datasets into a master dataset.
- Check data quality, missing values, duplicates, and key relationships.
- Explore visitor ratings, visit modes, attraction popularity, and attraction categories.
- Predict an attraction rating from selected visitor/trip details.
- Predict a likely visit mode from selected trip details.
- Explore attractions through an interactive Streamlit interface.

## Dashboard pages

1. **Overview** — high-level tourism metrics and exploratory charts.
2. **Rating Prediction** — predicts an estimated attraction rating using the trained model.
3. **Visit Mode Prediction** — predicts the likely visit mode using the trained classifier.
4. **Attraction Explorer** — browse and explore attraction information.

## Technology stack

- Python
- pandas and NumPy
- scikit-learn
- Plotly
- Streamlit
- Jupyter Notebook
- joblib / pickle for loading saved model artifacts

## Repository structure

```text
Tourism-Experience-Analytics/
├── Labmentix2.ipynb                 # Data preparation, EDA, and model development notebook
├── L2-app.py                        # Streamlit dashboard
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── data/
│   └── processed/
│       └── tourism_master_dataset.csv
└── models/
    ├── rating_prediction_model.pkl
    └── visit_mode_classification_model.pkl
```

The `data/processed/` and `models/` folders in this starter package contain `.gitkeep` placeholders. Put your actual project artifacts in those folders before running the app. Keep the filenames exactly as shown because the app expects those paths and names.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Tourism-Experience-Analytics.git
cd Tourism-Experience-Analytics
```

Replace `YOUR-USERNAME` with your GitHub username.

### 2. Create and activate a virtual environment (recommended)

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

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the data and trained models

Make sure these files exist:

```text
data/processed/tourism_master_dataset.csv
models/rating_prediction_model.pkl
models/visit_mode_classification_model.pkl
```

The processed CSV and model files are required by the dashboard. They are not included in this starter package; copy them from your completed local project. Only publish data and model artifacts that you are permitted to share. If a file exceeds GitHub's 100 MB per-file limit, use Git LFS or an appropriate data/model hosting service rather than a normal Git upload.

### 5. Run the Streamlit dashboard

```bash
python -m streamlit run L2-app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

### 6. Open the notebook

```bash
jupyter notebook Labmentix2.ipynb
```

If Jupyter is not installed in the environment, install it with:

```bash
pip install notebook
```

## Exploratory analysis snapshot

The completed analysis covered 52,930 transaction records. Some key observations from the analysis include:

- Ratings were concentrated at the higher end of the 1–5 scale; rating 5 was the most frequent score.
- Couples were the most common visit-mode group in the transaction data.
- Sacred Monkey Forest Sanctuary was the most frequently visited attraction in the analyzed data.
- Water Parks had the highest average rating among attraction types in the reported analysis.
- Business visitors had the highest average rating among visit modes in the reported analysis.

These are descriptive findings from this project's analyzed dataset, not predictions or claims about all tourism activity.

## Notes and limitations

- Prediction quality depends on the training data, preprocessing, selected features, and model evaluation. Add the actual evaluation metrics from your notebook here if you want to report model performance.
- The dashboard expects the processed CSV and two model artifacts at the exact paths listed above.
- Pickled/joblib model files should only be loaded from trusted sources. Keep the Python and scikit-learn versions compatible with the environment used to train the models.
- The dashboard uses an online Unsplash image and Google Fonts for parts of its visual design; those visual elements may require an internet connection.

## Future improvements

- Add model evaluation metrics and visualizations to the dashboard.
- Add automated tests for data processing and prediction inputs.
- Deploy the Streamlit app and link the live demo here.
- Add a data dictionary describing each field in the processed dataset.

## Author

**Your Name**  
Add your preferred portfolio, LinkedIn, or GitHub profile link here.

---

If you found this project useful, feel free to ⭐ the repository.
