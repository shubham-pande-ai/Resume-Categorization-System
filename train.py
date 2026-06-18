from pipeline import load_resume_data, train_pipeline


if __name__ == '__main__':
    data_path = 'Resume.csv'
    output_dir = 'artifacts'

    print(f'Loading dataset from {data_path}...')
    df = load_resume_data(data_path)

    print('Training resume classification pipeline...')
    result = train_pipeline(df, output_dir=output_dir)

    print(f"Saved artifacts to {result['output_dir']}")
    print(f"Validation accuracy: {result['accuracy']:.4f}")
    print('Classification report:')
    print(result['report'])
