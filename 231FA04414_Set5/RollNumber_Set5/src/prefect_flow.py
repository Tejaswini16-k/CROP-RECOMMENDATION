import joblib
from prefect import task, flow
from src.crop_pipeline import load_data, split_data, train_model, evaluate_model

@task
def load_task():
    return load_data()

@task
def split_task(df):
    return split_data(df)

@task
def train_task(X_train, y_train):
    return train_model(X_train, y_train)

@task
def evaluate_task(model, X_test, y_test):
    metrics = evaluate_model(model, X_test, y_test)
    joblib.dump(model, "orchestrated_crop_model.pkl")
    print("Evaluation:", metrics)
    print("Saved: orchestrated_crop_model.pkl")
    return metrics

@flow(name="Crop-Recommendation-Workflow")
def crop_recommendation_flow():
    df = load_task()
    X_train, X_test, y_train, y_test = split_task(df)
    model = train_task(X_train, y_train)
    return evaluate_task(model, X_test, y_test)

if __name__ == "__main__":
    print(crop_recommendation_flow())
