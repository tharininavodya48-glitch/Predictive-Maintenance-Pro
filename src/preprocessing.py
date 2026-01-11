import pandas as pd
import numpy as np

def calculate_rul(df):
    """
    Calculates the Remaining Useful Life (RUL) for each engine unit.
    """
    # 1. Get the maximum cycle for each unit
    max_cycle = df.groupby('unit_id')['cycles'].max().reset_index()
    max_cycle.columns = ['unit_id', 'max']
    
    # 2. Merge back to the original dataframe
    df = df.merge(max_cycle, on=['unit_id'], how='left')
    
    # 3. Calculate RUL
    df['RUL'] = df['max'] - df['cycles']
    
    # 4. Professional Clipping (Piecewise RUL)
    # We clip at 125 cycles to make the model more stable
    df['RUL'] = df['RUL'].clip(upper=125)
    
    # Drop the 'max' column as it is no longer needed
    df.drop('max', axis=1, inplace=True)
    
    return df

if __name__ == "__main__":
    # Test it using our ingestion script
    from ingestion import get_data
    
    raw_data = get_data('train_FD001.txt')
    processed_data = calculate_rul(raw_data)
    
    print("Preprocessed Data with RUL column:")
    print(processed_data[['unit_id', 'cycles', 'RUL']].head())