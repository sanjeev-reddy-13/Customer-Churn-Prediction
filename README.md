# Customer Churn Prediction

A cleaned and portable version of the churn prediction project.

## Structure

- `churn_project/data/` — source dataset
- `churn_project/src/` — pipeline and data generation code
- `churn_project/dashboard/` — Streamlit dashboard
- `churn_project/outputs/` — generated models, metrics, and plots

## Quick start

```powershell
cd "C:\Users\sanje\Downloads\customer_churn_prediction (1)"
pip install -r requirements.txt
cd churn_project
python src/generate_data.py
python src/churn_pipeline.py
streamlit run dashboard/app.py
```

## Notes

- The root `requirements.txt` is now available so installation works from the repo root.
- The pipeline and dashboard use project-relative paths, so beginners do not need to edit hard-coded locations.
- If you see missing artifact messages in the dashboard, run `python src/churn_pipeline.py` first.
