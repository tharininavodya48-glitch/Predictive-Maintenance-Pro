import pandas as pd
import os

def get_data(file_name):
    """
    Professional data loader for CMAPSS dataset.
    Args:
        file_name (str): Name of the file in the data folder.
    Returns:
        pd.DataFrame: Structured dataframe with column names.
    """
    # Define the path to your data folder
    data_path = os.path.join('data', file_name)
    
    # Define the column names based on NASA documentation
    index_names = ['unit_id', 'cycles']
    setting_names = ['setting_1', 'setting_2', 'setting_3']
    sensor_names = [f's_{i}' for i in range(1, 22)]
    col_names = index_names + setting_names + sensor_names
    
    # Read the space-separated file
    # Note: the file has extra spaces at the end, so we use sep='\s+'
    df = pd.read_csv(data_path, sep='\s+', header=None, names=col_names)
    
    print(f"Successfully loaded {file_name} with shape: {df.shape}")
    return df

if __name__ == "__main__":
    # This part allows you to test the script directly
    train_data = get_data('train_FD001.txt')
    print(train_data.head())