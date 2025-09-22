import requests
import json

url = "http://127.0.0.1:8080/predict"

headers = {
    "Content-Type": "application/json",
    "Accept": "application/json"
}

payload = {
    "LoanID":100,
    "Dependents": 2,
    "Education": "Graduate",
    "Self_Employed": "No",
    "TotalIncome": 50000,
    "LoanAmount": 150000,
    "Loan_Amount_Term": 360,
    "Credit_History": 1,
    "Residential_Assets_Value": 100000,
    "Commercial_Assets_Value": 50000,
    "Luxury_Assets_Value": 20000,
    "Bank_Asset_Value": 30000
}

response = requests.post(url, headers=headers, data=json.dumps(payload))

print("Status code:", response.status_code)

# Try to parse JSON only if status code is 200
if response.status_code == 200:
    print("Response JSON:", response.json())
else:
    print("Failed to get valid response from server")
