# Medical Insurance Cost Prediction

A machine-learning regression project that estimates an individual's medical insurance cost from demographic, lifestyle, and location-related information. It includes a Streamlit application for entering input details and viewing a model-generated estimate.

## Project Overview

The application uses a previously trained regression model with six input features:

| Feature | Description |
|---|---|
| Age | Age of the individual |
| Sex | Male or female |
| BMI | Body Mass Index |
| Children | Number of dependent children |
| Smoker | Whether the individual smokes |
| Region | Geographic region: northeast, northwest, southeast, or southwest |

The current application displays the predicted cost with a dollar sign.

## How It Works

1. The user enters the six input values in the Streamlit interface.
2. The inputs are converted into a Pandas DataFrame.
3. Categorical values are one-hot encoded using `pandas.get_dummies()`.
4. The encoded columns are aligned with the feature columns saved during model training.
5. The input features are transformed using the saved scaler.
6. The trained regression model generates an estimated insurance cost.
7. The estimate is displayed in the application.

## Repository Structure

```text
ML-Project-4_Medical-Insurance-Cost-Prediction/
├── .devcontainer/
│   └── devcontainer.json
├── Medical_Insurance_Cost_Prediction.pkl
├── Model_Columns.pkl
├── Scaler.pkl
├── app.py
├── requirements.txt
└── README.md
```

- **Medical_Insurance_Cost_Prediction.pkl** — serialized trained regression model.
- **Model_Columns.pkl** — saved feature-column names used to align prediction inputs.
- **Scaler.pkl** — fitted feature scaler used before prediction.
- **app.py** — Streamlit application.
- **requirements.txt** — Python dependencies.
- **.devcontainer/** — development-container configuration.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/anikettiwari670-alt/ML-Project-4_Medical-Insurance-Cost-Prediction.git
cd ML-Project-4_Medical-Insurance-Cost-Prediction
```

### 2. Create and activate a virtual environment (recommended)

Windows:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal (usually `http://localhost:8501`). Open it in your browser.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Current Project Scope and Limitations

- The repository contains the trained model and preprocessing artifacts, but does not include the training notebook or source dataset. Therefore, the training procedure, model-selection process, dataset provenance, and evaluation results cannot be independently verified from this repository.
- No R², MAE, RMSE, or other performance metric is stated because a verified evaluation result is not included.
- The application formats the prediction as dollars. Confirm the target variable's currency and units from the original dataset before interpreting or presenting estimates.
- The scaler and feature-column list must remain consistent with the model. Changing the encoding or preprocessing steps may produce incorrect predictions.
- The input ranges in the interface are basic UI limits, not validated clinical or insurance eligibility ranges.
- This is an educational machine-learning demonstration, not an official insurance quote or financial, medical, or underwriting advice.

## Recommended Improvements

- Add the original dataset (subject to its licence) and a reproducible training notebook or script.
- Document the dataset source, target variable, preprocessing steps, and selected regression algorithm.
- Report held-out test metrics such as MAE, RMSE, and R².
- Add input validation and clearer descriptions of BMI, region, currency, and prediction units.
- Add automated tests for preprocessing and prediction.
- Pin dependency versions in `requirements.txt` to improve reproducibility.

## Model File Safety

The model and preprocessing files are serialized with Joblib. Only load these files from a trusted source; loading untrusted serialized files can execute malicious code.

---

*An educational machine-learning project demonstrating regression-based prediction and deployment with Streamlit.*
