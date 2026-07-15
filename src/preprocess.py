import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess(df):
    # Remove customer ID
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    # Convert TotalCharges to numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Feature Engineering
    if "MonthlyCharges" in df.columns and "tenure" in df.columns:
        df["AvgChargePerMonth"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    if "tenure" in df.columns:
        df["LongTermCustomer"] = (df["tenure"] > 24).astype(int)

    if "MonthlyCharges" in df.columns:
        df["HighBill"] = (df["MonthlyCharges"] > 70).astype(int)

    encoder = LabelEncoder()

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = encoder.fit_transform(df[col])

    return df