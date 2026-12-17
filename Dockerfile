# Customer Churn Prediction & Retention Analytics — synthetic-data pipeline.
# Python standard library only, so the image needs no pip installs.
FROM python:3.12-slim

WORKDIR /app
COPY . .

# Regenerate the synthetic dataset, run the full pipeline, then the tests.
CMD ["sh", "-c", "python3 generate_dataset.py && python3 analysis.py && python3 -m unittest discover -s tests -v"]
