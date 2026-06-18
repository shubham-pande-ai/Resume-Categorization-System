import os

import pandas as pd
import streamlit as st

from predict import ResumeCategorizer

MODEL_PATH = os.path.join('artifacts', 'resume_pipeline.pkl')
ENCODER_PATH = os.path.join('artifacts', 'label_encoder.pkl')

# Hide Streamlit menu and footer controls
st.markdown(
    '''
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
    ''',
    unsafe_allow_html=True,
)


def load_model():
    return ResumeCategorizer(pipeline_path=MODEL_PATH, encoder_path=ENCODER_PATH)


def save_csv_results(df: pd.DataFrame, output_directory: str) -> str:
    os.makedirs(output_directory, exist_ok=True)
    output_path = os.path.join(output_directory, 'classified_resumes.csv')
    df.to_csv(output_path, index=False)
    return output_path


st.title('Resume Categorization Pipeline')
st.write('Upload a resume CSV or PDF resumes to classify.')

csv_file = st.file_uploader('Upload resume CSV file', type='csv', accept_multiple_files=False)
pdf_files = st.file_uploader('Upload PDF resume files', type='pdf', accept_multiple_files=True)
output_directory = st.text_input('Output Directory', 'categorized_resumes')

selected_text_column = None
if csv_file is not None:
    try:
        csv_file.seek(0)
        csv_df = pd.read_csv(csv_file)
        selected_text_column = st.selectbox('Select resume text column', csv_df.columns.tolist())
    except Exception as exc:
        st.error(f'Unable to read uploaded CSV: {exc}')
        csv_df = None

if st.button('Classify Resumes'):
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        st.error('Model artifacts not found. Run `python3 train.py` first.')
    elif not csv_file and not pdf_files:
        st.error('Please upload a CSV file or PDF resumes.')
    elif not output_directory.strip():
        st.error('Please enter an output directory.')
    else:
        classifier = load_model()
        results_df = pd.DataFrame()
        saved_file = None

        if csv_file is not None and selected_text_column:
            try:
                csv_file.seek(0)
                results_df = classifier.predict_csv_file(csv_file, text_column=selected_text_column)
                saved_file = save_csv_results(results_df, output_directory)
            except Exception as exc:
                st.error(f'Failed to classify CSV file: {exc}')
                results_df = pd.DataFrame()

        if pdf_files:
            pdf_results = classifier.categorize_uploaded_files(pdf_files, output_directory)
            if not pdf_results.empty:
                results_df = pd.concat([results_df, pdf_results], ignore_index=True) if not results_df.empty else pdf_results

        if results_df.empty:
            st.warning('No data was classified.')
        else:
            st.success('Resumes classified successfully.')
            st.dataframe(results_df)
            if saved_file:
                st.write(f'CSV results saved to: {saved_file}')
            st.write('Categories created:')
            category_column = 'Predicted Category' if 'Predicted Category' in results_df.columns else 'category'
            for category in sorted(results_df[category_column].unique()):
                st.write(f'- {category}')
