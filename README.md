# Resume Categorization Application

This repository now includes a full machine learning pipeline for resume categorization using text extracted from resumes.

## Project structure

- `pipeline.py` - data loading, preprocessing, model training, and artifact saving.
- `train.py` - train the ML pipeline from `Resume.csv` and save the trained model artifacts.
- `predict.py` - load trained artifacts and perform inference on PDF resumes.
- `app.py` - Streamlit web app that uses the trained pipeline for resume categorization.
- `requirements.txt` - project dependencies.
- `Resume.csv` - labeled resume dataset.
- `artifacts/` - generated model artifacts after training.

The Streamlit app is configured to use a dark theme only via `.streamlit/config.toml`.

## Setup

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Train the pipeline

Run the training script to build the TF-IDF + classifier pipeline and save artifacts.

```bash
python3 train.py
```

This will create the following files:

- `artifacts/resume_pipeline.pkl`
- `artifacts/label_encoder.pkl`

## Run the Streamlit app

Once the artifacts exist, launch the web app:

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

## Usage

- Upload a resume CSV file or PDF resume files.
- For CSV classification, the app detects a text column such as `Resume`, `resume`, `Text`, or `text`.
- Choose an output directory.
- Click **Classify Resumes**.
- The app displays predictions and lets you download the results as a CSV.
- PDF resumes are also copied into category folders under the output directory.
