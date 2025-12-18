from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import pandas as pd
import pickle
import dill

import config

DB_PATH = config.CONFIG['paths']['db_path']
MODEL_CUSTOM_PATH = config.CONFIG['paths']['model_custom_path']



app = FastAPI(title="Taxi Trip Duration API")

# load custom model
print(f"Loading the custom model from {MODEL_CUSTOM_PATH}")
with open(MODEL_CUSTOM_PATH, "rb") as file:
    model_custom = dill.load(file)

class TaxiTrip(BaseModel):
    id: Optional[str]
    vendor_id: int
    pickup_datetime: str
    passenger_count: int
    pickup_longitude: float
    pickup_latitude: float
    dropoff_longitude: float
    dropoff_latitude: float
    store_and_fwd_flag: str


@app.post("/predict_custom")
def predict_custom(trip: TaxiTrip):

    # get prediction
    input_data = pd.DataFrame([trip.model_dump()])
    result = model_custom.predict(input_data)[0]

    # return prediction round to 2 decimals
    return {"Predicted Trip Duration (s)": float(result.round(2))}

if __name__ == '__main__':
    uvicorn.run("main:app", host="0.0.0.0",
                port=8000, reload=True)
