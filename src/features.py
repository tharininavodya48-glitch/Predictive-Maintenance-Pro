import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def engineer_features(df):
    """
    Standard Professional Feature Engineering:
    1. Removes constant sensors
    2. Creates rolling averages
    3. Scales the data
    """
    # 1. Sensors to keep (Removing sensors that are constant/useless in FD001)
    # Professional Tip: We found these by looking for zero standard deviation in EDA
    useful_sensors = ['s_2', 's_3', 's_4', 's_7', 's_8', 's_9', 's_11', 
                      's_12', 's_13', 's_14', 's_15', 's_17', 's_20', 's_21']
    
    features = ['unit_id', 'cycles', 'setting_1', 'setting_2'] + useful_sensors
    df_filtered = df[features + ['RUL']].copy()

    # 2. Rolling Window Features (Smoothing the noise)
    window_size = 5
    for sensor in useful_sensors:
        # Calculate moving average for each engine unit
        df_filtered[f'{sensor}_rolling_mean'] = df_filtered.groupby('unit_id')[sensor].transform(
            lambda x: x.rolling(window=window_size).mean()
        )
    
    # Fill the 'NaN' values created by the rolling window (the first 4 rows of each engine)
    df_filtered = df_filtered.fillna(method='bfill')

    # 3. Scaling (Standard practice for ML)
    scaler = MinMaxScaler()
    # We scale everything except unit_id and RUL
    cols_to_scale = df_filtered.columns.difference(['unit_id', 'RUL'])
    df_filtered[cols_to_scale] = scaler.fit_transform(df_filtered[cols_to_scale])

    return df_filtered, scaler

if __name__ == "__main__":
    from ingestion import get_data
    from preprocessing import calculate_rul
    
    # Run the full pipeline so far
    df = get_data('train_FD001.txt')
    df = calculate_rul(df)
    df_final, scaler = engineer_features(df)
    
    print("Feature Engineering Complete!")
    print(f"Original columns: {len(df.columns)}")
    print(f"New columns (with rolling averages): {len(df_final.columns)}")
    print(df_final.head())