import pickle
import numpy as np
import common
from sklearn.metrics import mean_squared_error,r2_score
from model.load_data import load_random_test_data
from model.train import preprocess_data  # fonction de preprocessing avec artifacts

MODEL_PATH = common.CONFIG['paths']['model_path']
ARTIFACTS_PATH = common.CONFIG['paths']['artifacts_path']

# -----------------------------
# Load model / artifacts
# -----------------------------
def load_model(path):
    print(f"Loading the model from {path}")
    with open(path, "rb") as file:
        model = pickle.load(file)
    print("Done")
    return model

def load_artifacts(path):
    print(f"Loading preprocessing artifacts from {path}")
    with open(path, "rb") as file:
        artifacts = pickle.load(file)
    print("Done")
    return artifacts



# -----------------------------
# Test function
# -----------------------------
def test_model(model, artifacts):
    print("Testing the model")

    # Load random test data
    X, y = load_random_test_data()

    # Preprocess using artifacts
    X_proc = preprocess_data(X, artifacts)

    # Define features used in pipeline
    num_features = ['log_distance_haversine', 'hour',
                'abnormal_period', 'is_high_traffic_trip', 'is_high_speed_trip',
                'is_rare_pickup_point', 'is_rare_dropoff_point']
    cat_features = ['weekday', 'month']
    test_features = num_features + cat_features

    # Predict
    y_pred = model.predict(X_proc[test_features])

    # Metrics
    rmsle = np.sqrt(mean_squared_error(y, y_pred))
    r2 = r2_score(y, y_pred)
    print(f"Test RMSLE = {rmsle:.4f}")
    print(f"Test R2 = {r2:.4f}")

    # Combine results
    df_results = X.copy()
    df_results['y_true'] = y
    df_results['y_pred'] = y_pred

    print(df_results.head())
    return df_results

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    model = load_model(MODEL_PATH)
    artifacts = load_artifacts(ARTIFACTS_PATH)
    df_results = test_model(model, artifacts)
