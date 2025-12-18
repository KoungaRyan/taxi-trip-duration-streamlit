import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
import sqlite3
import os
import common

DB_PATH = common.CONFIG['paths']['db_path']
data_path = common.CONFIG['paths']['data_path']
RANDOM_STATE = int(common.CONFIG['ml']['random_state'])

def read_data():
    path = data_path
    data = pd.read_csv(path, compression='zip')
    data = data.drop(columns=['id','dropoff_datetime'])
    data['pickup_datetime'] = pd.to_datetime(data['pickup_datetime'])
    X = data.drop(columns=['trip_duration'])
    y = data['trip_duration']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=RANDOM_STATE)
    db_dir = os.path.dirname(DB_PATH)
    if not os.path.exists(db_dir):
        os.makedirs(db_dir)
    print(f"Saving train and test data to a database: {DB_PATH}")
    with sqlite3.connect(DB_PATH) as con:
        # cur = con.cursor()
        # cur.execute("DROP TABLE IF EXISTS train")
        # cur.execute("DROP TABLE IF EXISTS test")
        X_train.to_sql(name='X_train', con=con, if_exists="replace", index=False)
        X_test.to_sql(name='X_test', con=con, if_exists="replace", index=False)
        y_train.to_sql(name='y_train', con=con, if_exists="replace", index=False)
        y_test.to_sql(name='y_test', con=con, if_exists="replace", index=False)

def test_download_data():
    with sqlite3.connect(DB_PATH) as con:
        cur = con.cursor()

        print(f"Reading train data from the database: {DB_PATH}")
        # getting the number of lines in train table
        res = cur.execute("SELECT COUNT(*) FROM X_train")
        n_rows = res.fetchone()[0]
        # getting the number of columns in train table
        res = cur.execute("SELECT * FROM X_train LIMIT 1")
        n_cols = len(res.description)
        print(f'Train data: {n_rows} x {n_cols}')
        # show column names
        # # for column in res.description:
        # #     print(column[0])

        print(f"Reading test data from the database: {DB_PATH}")
        # getting the number of lines in test table
        res = cur.execute("SELECT COUNT(*) FROM X_test")
        n_rows = res.fetchone()[0]
        # getting the number of columns in test table
        res = cur.execute("SELECT * FROM X_test LIMIT 1")
        n_cols = len(res.description)
        print(f'Test data: {n_rows} x {n_cols}')

if __name__ == "__main__":

    read_data()
    test_download_data()
