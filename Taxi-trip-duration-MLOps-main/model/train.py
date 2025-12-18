from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
import os
import pickle
import numpy as np
import pandas as pd

from model.load_data import load_train_data, load_test_data
import common

MODEL_PATH = common.CONFIG['paths']['model_path']
ARTIFACTS_PATH = common.CONFIG['paths']['artifacts_path']

# -------------------------------------
# Preprocessing utils (fit + transform)
# -------------------------------------
def haversine_array(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    AVG_EARTH_RADIUS = 6371  # in km
    lat = lat2 - lat1
    lng = lng2 - lng1
    d = np.sin(lat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(lng * 0.5) ** 2
    h = 2 * AVG_EARTH_RADIUS * np.arcsin(np.sqrt(d))
    return h

def is_high_traffic_trip(X):
  return ((X['hour'] >= 8) & (X['hour'] <= 19) & (X['weekday'] >= 0) & (X['weekday'] <= 4)) | \
         ((X['hour'] >= 13) & (X['hour'] <= 20) & (X['weekday'] == 5))

def is_high_speed_trip(X):
  return ((X['hour'] >= 2) & (X['hour'] <= 5) & (X['weekday'] >= 0) & (X['weekday'] <= 4)) | \
         ((X['hour'] >= 4) & (X['hour'] <= 7) & (X['weekday'] >= 5) & (X['weekday'] <= 6))
         
def is_rare_point(X, latitude_column, longitude_column, qmin_lat, qmax_lat, qmin_lon, qmax_lon):
  lat_min = X[latitude_column].quantile(qmin_lat)
  lat_max = X[latitude_column].quantile(qmax_lat)
  lon_min = X[longitude_column].quantile(qmin_lon)
  lon_max = X[longitude_column].quantile(qmax_lon)

  res = (X[latitude_column] < lat_min) | (X[latitude_column] > lat_max) | \
        (X[longitude_column] < lon_min) | (X[longitude_column] > lon_max)
  return res


def fit_preprocess(X):
    """
    Fit preprocessing logic on TRAIN data only
    Returns preprocessing artifacts
    """
    X = X.copy()
    X['pickup_datetime'] = pd.to_datetime(X['pickup_datetime'], errors='coerce')
    X['pickup_date'] = X['pickup_datetime'].dt.date

    # Abnormal dates
    df_abnormal_dates = X.groupby('pickup_date').size()
    abnormal_dates = df_abnormal_dates[df_abnormal_dates < 6300].index

    # Rare pickup/dropoff quantiles
    artifacts = {
        "abnormal_dates": abnormal_dates,
        "pickup_lat_min": X['pickup_latitude'].quantile(0.01),
        "pickup_lat_max": X['pickup_latitude'].quantile(0.995),
        "pickup_lon_min": X['pickup_longitude'].quantile(0.0),
        "pickup_lon_max": X['pickup_longitude'].quantile(0.95),
        "drop_lat_min": X['dropoff_latitude'].quantile(0.01),
        "drop_lat_max": X['dropoff_latitude'].quantile(0.995),
        "drop_lon_min": X['dropoff_longitude'].quantile(0.005),
        "drop_lon_max": X['dropoff_longitude'].quantile(0.95),
    }
    return artifacts

def preprocess_data(X, artifacts):
    """
    Apply preprocessing using fitted artifacts
    """
    X = X.copy()
    X['pickup_datetime'] = pd.to_datetime(X['pickup_datetime'], errors='coerce')
    X['pickup_date'] = X['pickup_datetime'].dt.date
    X['weekday'] = X['pickup_datetime'].dt.weekday
    X['month'] = X['pickup_datetime'].dt.month
    X['hour'] = X['pickup_datetime'].dt.hour
    X['abnormal_period'] = X['pickup_date'].isin(artifacts['abnormal_dates']).astype(int)

    # Distance
    distance = haversine_array(
        X['pickup_latitude'], X['pickup_longitude'],
        X['dropoff_latitude'], X['dropoff_longitude']
    )
    X['log_distance_haversine'] = np.log1p(distance)

    # Traffic / speed flags
    X['is_high_traffic_trip'] = is_high_traffic_trip(X).astype(int)
    X['is_high_speed_trip'] = is_high_speed_trip(X).astype(int)

    # Rare pickup / dropoff points
    X['is_rare_pickup_point'] = (
        (X['pickup_latitude'] < artifacts['pickup_lat_min']) |
        (X['pickup_latitude'] > artifacts['pickup_lat_max']) |
        (X['pickup_longitude'] < artifacts['pickup_lon_min']) |
        (X['pickup_longitude'] > artifacts['pickup_lon_max'])
    ).astype(int)

    X['is_rare_dropoff_point'] = (
        (X['dropoff_latitude'] < artifacts['drop_lat_min']) |
        (X['dropoff_latitude'] > artifacts['drop_lat_max']) |
        (X['dropoff_longitude'] < artifacts['drop_lon_min']) |
        (X['dropoff_longitude'] > artifacts['drop_lon_max'])
    ).astype(int)

    # Keep final columns
    final_columns = [
        'vendor_id', 'pickup_datetime', 'passenger_count',
        'pickup_longitude', 'pickup_latitude',
        'dropoff_longitude', 'dropoff_latitude',
        'store_and_fwd_flag',
        'pickup_date', 'weekday', 'month', 'hour',
        'abnormal_period',
        'log_distance_haversine',
        'is_high_traffic_trip',
        'is_high_speed_trip',
        'is_rare_pickup_point',
        'is_rare_dropoff_point'
    ]
    return X

# -----------------------------
# Colonnes pour le pipeline
# -----------------------------
num_features = ['log_distance_haversine', 'hour',
                'abnormal_period', 'is_high_traffic_trip', 'is_high_speed_trip',
                'is_rare_pickup_point', 'is_rare_dropoff_point']
cat_features = ['weekday', 'month']
pipeline_features = num_features + cat_features

# -----------------------------
# Training
# -----------------------------
def train_model():
    print("Building a Ridge regression pipeline")

    # Load train data
    X_train, y_train = load_train_data()

    # Fit preprocessing on train
    artifacts = fit_preprocess(X_train)

    # Apply preprocessing
    X_train_proc = preprocess_data(X_train, artifacts)

    # Pipeline
    column_transformer = ColumnTransformer([
        ('ohe', OneHotEncoder(handle_unknown="ignore"), cat_features),
        ('scaling', StandardScaler(), num_features)
    ])

    pipeline = Pipeline(steps=[
        ('preprocessing', column_transformer),
        ('regression', Ridge())
    ])

    pipeline.fit(X_train_proc[pipeline_features], y_train)

    # Evaluation on train
    y_pred_train = pipeline.predict(X_train_proc[pipeline_features])
    rmsle_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
    r2_train = r2_score(y_train, y_pred_train)
    print(f"Train RMSLE = {rmsle_train:.4f}, R2 = {r2_train:.4f}")

    return pipeline, artifacts

# -----------------------------
# Evaluation
# -----------------------------
def evaluate_model(pipeline, artifacts):
    print("Evaluating the model")

    X_test, y_test = load_test_data()
    X_test_proc = preprocess_data(X_test, artifacts)

    y_pred_test = pipeline.predict(X_test_proc[pipeline_features])
    rmsle_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2_test = r2_score(y_test, y_pred_test)
    print(f"Test RMSLE = {rmsle_test:.4f}, R2 = {r2_test:.4f}")

    return rmsle_test, r2_test

# -----------------------------
# Persistence
# -----------------------------
def persist_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved to {path}")

def persist_artifacts(artifacts, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(artifacts, f)
    print(f"Artifacts saved to {path}")

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    model, artifacts = train_model()
    evaluate_model(model, artifacts)
    persist_model(model, MODEL_PATH)
    persist_artifacts(artifacts, ARTIFACTS_PATH)