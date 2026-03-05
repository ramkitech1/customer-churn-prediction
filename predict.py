import joblib
import numpy as np
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "churn_model.pkl"

print("Loading model from:", MODEL_PATH)

model = joblib.load(MODEL_PATH)



print("Enter Customer Data")

age = int(input("Age: "))
gender = input("Gender (Male/Female): ")
subscription = input("Subscription Type (Basic/Standard/Premium): ")
monthly = float(input("Monthly Charges: "))
contract = int(input("Contract Length (months): "))


gender_val = 1 if gender.lower() == "male" else 0

sub_map = {
    "basic": 0,
    "premium": 1,
    "standard": 2
}

subscription_val = sub_map[subscription.lower()]

data = np.array([[age, gender_val, subscription_val, monthly, contract]])

prediction = model.predict(data)

if prediction[0] == 1:
    print("Prediction: Customer Likely To Churn")
else:
    print("Prediction: Customer Will Stay")