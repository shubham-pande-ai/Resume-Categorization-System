import os
from typing import List, Optional

import joblib
import pandas as pd
from pypdf import PdfReader


class ResumeCategorizer:
    def __init__(self, pipeline_path: str = os.path.join('artifacts', 'resume_pipeline.pkl'), encoder_path: str = os.path.join('artifacts', 'label_encoder.pkl')):
        if not os.path.exists(pipeline_path) or not os.path.exists(encoder_path):
            raise FileNotFoundError(
                'Model artifacts not found. Run `python3 train.py` first to create artifacts in the artifacts/ directory.'
            )

        self.pipeline = joblib.load(pipeline_path)
        self.label_encoder = joblib.load(encoder_path)

    def predict_texts(self, texts: List[str]) -> List[str]:
        numeric_predictions = self.pipeline.predict([str(text) for text in texts])
        return [self.label_encoder.inverse_transform([pred])[0] for pred in numeric_predictions]

    def _find_text_column(self, df: pd.DataFrame, text_column: Optional[str] = None) -> str:
        columns = [str(col).strip() for col in df.columns]
        if text_column:
            if text_column in df.columns:
                return text_column
            lowered = [col.lower() for col in columns]
            if text_column.lower() in lowered:
                return df.columns[lowered.index(text_column.lower())]

        candidates = ['Resume', 'resume', 'Text', 'text', 'resume_text', 'Resume Text', 'content', 'Content']
        for candidate in candidates:
            if candidate in df.columns:
                return candidate
            if candidate.lower() in [col.lower() for col in columns]:
                return df.columns[[col.lower() for col in columns].index(candidate.lower())]

        raise ValueError(
            'Unable to detect the resume text column in the CSV. Please select the resume text column from the uploaded file.'
        )

    def predict_dataframe(self, df: pd.DataFrame, text_column: Optional[str] = None) -> pd.DataFrame:
        text_column = self._find_text_column(df, text_column)
        df = df.copy()
        df[text_column] = df[text_column].astype(str)
        df['Predicted Category'] = self.predict_texts(df[text_column].tolist())
        return df

    def predict_csv_file(self, uploaded_file, text_column: Optional[str] = None) -> pd.DataFrame:
        df = pd.read_csv(uploaded_file)
        return self.predict_dataframe(df, text_column=text_column)

    def categorize_uploaded_files(self, uploaded_files, output_directory: str):
        results = []
        os.makedirs(output_directory, exist_ok=True)

        for uploaded_file in uploaded_files:
            if uploaded_file.name.lower().endswith('.pdf'):
                reader = PdfReader(uploaded_file)
                text = ' '.join(page.extract_text() or '' for page in reader.pages)
                category = self.predict_texts([text])[0]

                category_folder = os.path.join(output_directory, category)
                os.makedirs(category_folder, exist_ok=True)

                target_path = os.path.join(category_folder, uploaded_file.name)
                with open(target_path, 'wb') as out_file:
                    out_file.write(uploaded_file.getbuffer())

                results.append({'filename': uploaded_file.name, 'category': category})

        return pd.DataFrame(results)
