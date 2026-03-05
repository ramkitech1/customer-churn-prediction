import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess(data_path):

    df = pd.read_csv(data_path)

   
    df = df.dropna()

    
    le_gender = LabelEncoder()
    le_sub = LabelEncoder()
    le_churn = LabelEncoder()

    df["Gender"] = le_gender.fit_transform(df["Gender"])
    df["SubscriptionType"] = le_sub.fit_transform(df["SubscriptionType"])
    df["Churn"] = le_churn.fit_transform(df["Churn"])

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    return X, y