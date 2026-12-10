# Disease Prediction

A CodeAlpha machine learning project that predicts:

- Healthy / Low Risk
- Type 2 Diabetes
- Hypertension / Cardiovascular Risk

## Files

- `Untitled1.ipynb` - data generation, model training, FastAPI backend, and Streamlit interface
- `train_model.py` - preprocessing and model training pipeline
- `main.py` - FastAPI prediction backend
- `app.py` - Streamlit user interface
- `disease_model_pipeline.joblib` - trained classification pipeline
- `metadata.json` - model metrics and feature information
- `synthetic_patient_data.csv` - generated training dataset

## Run

```bash
pip install -r requirements.txt
python train_model.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`.
