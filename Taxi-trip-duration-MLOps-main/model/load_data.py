import sqlite3
import pandas as pd
import common
DB_PATH = common.CONFIG['paths']['db_path']



def load_train_data():
    print(f"Reading train data from the database: {DB_PATH}")
    con = sqlite3.connect(DB_PATH)
    X_train = pd.read_sql('SELECT * FROM X_train', con)
    y_train = pd.read_sql('SELECT * FROM y_train', con)
    con.close()
    X = X_train
    y = y_train
    return X, y


def load_test_data():
    print(f"Reading test data from the database: {DB_PATH}")
    con = sqlite3.connect(DB_PATH)
    X_test = pd.read_sql(f'SELECT * FROM X_test', con)
    y_test = pd.read_sql(f'SELECT * FROM y_test', con)
    con.close()
    X = X_test
    y = y_test
    return X, y


def load_random_test_data(n_samples=5):
    print(f"Reading random test data from the database: {DB_PATH}")
    con = sqlite3.connect(DB_PATH)
    X_test = pd.read_sql(f'SELECT * FROM X_test ORDER BY RANDOM() LIMIT {n_samples}', con)
    y_test = pd.read_sql(f'SELECT * FROM y_test ORDER BY RANDOM() LIMIT {n_samples}', con)
    con.close()
    X = X_test
    y = y_test
    return X, y

