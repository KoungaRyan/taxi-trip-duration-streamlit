import pandas as pd
import dill
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

from model.load_data import load_random_test_data
import common

MODEL_PATH = common.CONFIG['paths']['model_custom_path']



# Load model
def load_model(path):
    print(f"Loading custom model from {path}")
    with open(path, "rb") as file:
        model = dill.load(file)
    print("Done")
    return model


# Test model on raw data
def test_model(model):
    print("Testing custom model")

    # Load RAW random test data
    X_raw, y_true = load_random_test_data()
    # Predict
    y_pred = model.predict(X_raw)
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"Test R2: {r2:.2f}")
    print(f"Test RMSE: {rmse:.2f}")

    # Build result dataframe
    df_results = X_raw.copy()
    df_results['y_true'] = y_true.values
    df_results['y_pred'] = np.round(y_pred, 2)
    df_results['abs_error'] = np.abs(df_results['y_true'] - df_results['y_pred'])

    print(df_results.head(10))
    return df_results


# Main
if __name__ == "__main__":
    model = load_model(MODEL_PATH)
    test_model(model)
