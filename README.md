# PhishCatcher

A defensive Machine Learning project that classifies URL text as legitimate-like
or phishing/suspicious. The application analyses URL structure locally and does
not visit submitted URLs.

## Features
- URL lexical feature extraction
- Logistic Regression, Decision Tree, Random Forest, Extra Trees and SVM comparison
- Model selection prioritising phishing recall, then F1 and precision
- Accuracy, precision, recall, F1, classification report and confusion matrix
- Streamlit dashboard for single and CSV batch prediction
- Local model inference

## 1. Requirements
- Windows 10/11
- Python 3.10 or newer (Python 3.12 is a good choice)
- VS Code

## 2. Open the project
Open the `PhishCatcher` folder in VS Code.

## 3. Create and activate a virtual environment (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```
If `py -3.12` is unavailable, use `py -m venv .venv`.

## 4. Install libraries
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Add the dataset
Save a labelled CSV file as:
`dataset/phishing_data.csv`

It must have columns named exactly `url` and `label`.
Use `1` for phishing and `0` for legitimate. See `dataset/README.md`.

## 6. Train and evaluate
```powershell
python train_model.py
```
The script saves:
- `models/phishing_model.joblib`
- `models/model_metadata.json`
- `reports/model_comparison.csv`
- `reports/classification_report.txt`
- `reports/confusion_matrix.png`

## 7. Run the dashboard
```powershell
streamlit run app.py
```
Streamlit will show a local address, normally `http://localhost:8501`.

## 8. Test
- Enter a URL in the single URL tab.
- Upload a CSV with a `url` column in the bulk tab.
- Review model outputs and generated reports.

## Dataset and evaluation cautions
- Use a reputable labelled dataset and review its licence.
- Remove exact duplicates before splitting; the training script does this.
- For stronger evaluation, split by registered domain or time so near-duplicate
  URLs/domains do not appear in both train and test sets.
- Do not report accuracy from a tiny demonstration dataset.
- Prioritise phishing recall, but also inspect precision and false positives.
- A model prediction is not a safety guarantee.

## Project scope
This version is a local Streamlit application with local model inference. It is
not yet a Chrome extension and does not inspect live page content, redirects,
certificates, or domain reputation. A browser extension can be a separate
extension phase after this version is tested.

## Live Demo

Try the PhishCatcher application here:

https://phishcatchermlbasedphishingurldetection-b8y5xzcdgihldbqdvbrsb9.streamlit.app/



