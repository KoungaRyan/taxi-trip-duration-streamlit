import pandas as pd
import numpy as np

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

import os
import dill

from model.load_data import load_train_data, load_test_data
import common

MODEL_PATH = common.CONFIG['paths']['model_custom_path']



# Custom Taxi Trip Duration Model
class TaxiTripDurationModel:

    def __init__(self, model):
        self.model = model

        # final features used by the model
        self.num_features = [
            'log_distance_haversine',
            'hour',
            'passenger_count',
            'abnormal_period',
            'is_high_traffic_trip',
            'is_high_speed_trip'
        ]

        self.cat_features = [
            'weekday',
            'month',
            'vendor_id',
            'store_and_fwd_flag'
        ]

        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', 'passthrough', self.num_features),
                ('cat', OneHotEncoder(handle_unknown='ignore'), self.cat_features)
            ]
        )

        self.pipeline = Pipeline(
            steps=[
                ('preprocess', self.preprocessor),
                ('model', self.model)
            ]
        )

    # Feature engineering from RAW data
    def __feature_engineering(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # datetime parsing
        X['pickup_datetime'] = pd.to_datetime(X['pickup_datetime'])

        # time features
        X['hour'] = X['pickup_datetime'].dt.hour
        X['weekday'] = X['pickup_datetime'].dt.weekday
        X['month'] = X['pickup_datetime'].dt.month

        # haversine distance
        def haversine(lat1, lon1, lat2, lon2):
            R = 6371
            lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
            return 2 * R * np.arcsin(np.sqrt(a))

        X['distance_haversine'] = haversine(
            X['pickup_latitude'],
            X['pickup_longitude'],
            X['dropoff_latitude'],
            X['dropoff_longitude']
        )

        X['log_distance_haversine'] = np.log1p(X['distance_haversine'])

        # heuristic features
        X['abnormal_period'] = ((X['hour'] < 6) | (X['hour'] > 22)).astype(int)
        X['is_high_traffic_trip'] = (
            (X['hour'].between(7, 9)) | (X['hour'].between(16, 19))
        ).astype(int)
        X['is_high_speed_trip'] = (X['distance_haversine'] > 10).astype(int)

        return X[self.num_features + self.cat_features]

    # Target transformation
    def __preprocess_target(self, y):
        return np.log1p(y)

    def __postprocess_target(self, y_pred):
        return np.expm1(y_pred)

    # Fit / Predict
    def fit(self, X, y):
        X_feat = self.__feature_engineering(X)
        y_proc = self.__preprocess_target(y)
        self.pipeline.fit(X_feat, y_proc)
        return self

    def predict(self, X):
        try:
            check_is_fitted(self.pipeline)
            X_feat = self.__feature_engineering(X)
            raw_pred = self.pipeline.predict(X_feat)
            return self.__postprocess_target(raw_pred)
        except NotFittedError:
            raise RuntimeError("Model is not fitted yet")



def train_model():
    print("Training TaxiTripDurationModel")

    X_train, y_train = load_train_data()

    model = Ridge(alpha=1.0)
    wrapped_model = TaxiTripDurationModel(model)
    wrapped_model.fit(X_train, y_train)

    y_pred = wrapped_model.predict(X_train)
    rmse = np.sqrt(mean_squared_error(y_train, y_pred))
    r2 = r2_score(y_train, y_pred)
    print(f"Train R2: {r2:.2f}")
    print(f"Train RMSE: {rmse:.2f}")

    return wrapped_model


def evaluate_model(model):
    print("Evaluating model")

    X_test, y_test = load_test_data()
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"Test R2: {r2:.2f}")
    print(f"Test RMSE: {rmse:.2f}")

    return rmse

def persist_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        dill.settings['recurse'] = True
        dill.dump(model, f)



if __name__ == "__main__":
    model = train_model()
    evaluate_model(model)
    persist_model(model, MODEL_PATH)
