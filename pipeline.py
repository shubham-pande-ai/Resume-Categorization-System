import os
import re
from typing import Dict, Optional

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer #text into numbers
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


def load_resume_data(csv_path: str = 'Resume.csv') -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_columns = {'Resume', 'Category'}
    missing_columns = required_columns.difference(set(df.columns))
    if missing_columns:
        raise ValueError(f'Missing required columns in {csv_path}: {missing_columns}')

    df = df[['Resume', 'Category']].copy()
    df['Category'] = df['Category'].astype(str).str.strip() #Cleans category names.
    df = df[df['Resume'].str.len() > 0].reset_index(drop=True)
    return df


def build_pipeline() -> Pipeline:
    return Pipeline([
        (
            'tfidf',
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_df=0.9,         #Ignores words appearing in more than 90% resumes.
                min_df=2,           # ignores words appearing in less than 2 resumes.
                max_features=20000,
                stop_words='english',
            ),
        ),
        ('classifier', LogisticRegression(max_iter=500, solver='lbfgs', random_state=42)),
    ])  # lbfgs : Optimization algorithm used internally.


def prepare_labels(df: pd.DataFrame) -> (pd.Series, pd.Series, LabelEncoder): # type: ignore
    encoder = LabelEncoder()
    y = encoder.fit_transform(df['Category'])
    X = df['Resume']
    return X, y, encoder


def save_artifacts(pipeline: Pipeline, encoder: LabelEncoder, output_dir: str = 'artifacts') -> None:
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(pipeline, os.path.join(output_dir, 'resume_pipeline.pkl'))
    joblib.dump(encoder, os.path.join(output_dir, 'label_encoder.pkl'))

# main function
def train_pipeline(
    df: pd.DataFrame,
    output_dir: str = 'artifacts',
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, object]:
    X, y, encoder = prepare_labels(df)

    # Ensures all categories are evenly distributed in train/test sets.
    stratify = y if len(set(y)) > 1 and pd.Series(y).value_counts().min() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=stratify,
        random_state=random_state,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=encoder.classes_, zero_division=0)

    save_artifacts(pipeline, encoder, output_dir=output_dir)

    return {
        'pipeline': pipeline,
        'label_encoder': encoder,
        'accuracy': accuracy,
        'report': report,
        'output_dir': output_dir,
    }
