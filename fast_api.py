# Importing Dependencies
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import joblib
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path

# Adding the project root to sys.path to avoid module not found errors
PACKAGE_ROOT = Path(os.path.abspath(os.path.dirname(__file__))).parent
sys.path.append(str(PACKAGE_ROOT))

# Then perform import
from my_model.config import config
from my_model.processing.data_handling import Dataset  # If you need it elsewhere


# Load the classification pipeline once when starting the app
classification_pipeline = Dataset.load_pipeline(pipeline_to_load=config.MODEL_NAME)

app = FastAPI()

# Pydantic model for request parsing
class Loan(BaseModel):
    LoanID:int
    Dependents: int
    Education: str
    Self_Employed: str
    TotalIncome: int  # income_annum
    LoanAmount: int
    Loan_Amount_Term: int  # loan_term
    Credit_History: int  # cibil_score
    Residential_Assets_Value: int
    Commercial_Assets_Value: int
    Luxury_Assets_Value: int
    Bank_Asset_Value: int

@app.get('/')
def index():
    return {'message': 'Welcome to Loan Prediction App'}

@app.post('/predict')
def predict_loan_status(loan_details: Loan):
    data = loan_details.model_dump()
    
    # Map incoming request fields to the model's expected features
    new_data = {
        'loan_id':data['LoanID'],
        'no_of_dependents': data['Dependents'],
        'education': data['Education'],
        'self_employed': data['Self_Employed'],
        'income_annum': data['TotalIncome'],
        'loan_amount': data['LoanAmount'],
        'loan_term': data['Loan_Amount_Term'],
        'cibil_score': data['Credit_History'],
        'residential_assets_value': data['Residential_Assets_Value'],
        'commercial_assets_value': data['Commercial_Assets_Value'],
        'luxury_assets_value': data['Luxury_Assets_Value'],
        'bank_asset_value': data['Bank_Asset_Value']
    }

    # Create DataFrame for prediction
    df = pd.DataFrame([new_data])

    # Make prediction
    prediction = classification_pipeline.predict(df)

    # Interpret prediction
    pred = 'Approved' if prediction[0] == 1 else 'Rejected'

    return {'Status of Loan Application': pred}

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8080)
