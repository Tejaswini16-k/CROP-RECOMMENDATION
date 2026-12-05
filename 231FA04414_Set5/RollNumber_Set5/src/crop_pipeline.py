import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

FEATURES = [
    "nitrogen", "phosphorus", "potassium",
    "temperature_c", "rainfall_mm", "soil_ph", "humidity_pct"
]
TARGET = "crop"
DATA_FILE = "set5_crop_recommendation.csv"

def load_data(path=DATA_FILE):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    return df.drop_duplicates().dropna(subset=[TARGET])

def split_data(df):
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

def train_model(X_train, y_train):
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100, random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(
            y_test, pred, average="macro", zero_division=0
        ))
    }

if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    model = train_model(X_train, y_train)
    print(evaluate_model(model, X_test, y_test))
