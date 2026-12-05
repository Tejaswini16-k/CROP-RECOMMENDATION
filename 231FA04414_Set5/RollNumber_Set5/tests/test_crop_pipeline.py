from pathlib import Path
import pytest
from src.crop_pipeline import load_data, split_data, train_model, evaluate_model

DATA = Path("set5_crop_recommendation.csv")

@pytest.mark.skipif(not DATA.exists(), reason="Add the provided CSV to project root")
def test_load_and_train_pipeline():
    df = load_data()
    assert not df.empty
    assert "crop" in df.columns

    X_train, X_test, y_train, y_test = split_data(df)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
