import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Import our previous steps
from ingestion import get_data
from preprocessing import calculate_rul
from features import engineer_features

def train():
    print("--- Starting Professional Training Pipeline ---")
    
    # 1. Prepare Data
    df = get_data('train_FD001.txt')
    df = calculate_rul(df)
    df_final, scaler = engineer_features(df)
    
    # 2. Feature/Target Split
    # We drop 'RUL' from X (because it's the answer) and 'unit_id' (it's just a label)
    X = df_final.drop(['RUL', 'unit_id'], axis=1)
    y = df_final['RUL']
    
    # 3. Train/Test Split (80% train, 20% validation)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Initialize XGBoost
    # These parameters are 'Standard' for a good baseline
    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )
    
    print("Training the model... please wait.")
    model.fit(X_train, y_train)
    
    # 5. Evaluate
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print(f"\nTraining Complete!")
    print(f"Mean Absolute Error: {mae:.2f} cycles")
    print(f"R2 Score (Accuracy Trend): {r2:.2f}")
    
    # 6. Save the Model and Scaler (The 'Professional' output)
    joblib.dump(model, 'models/maintenance_model.joblib')
    joblib.dump(scaler, 'models/scaler.joblib')
    print("\nModel and Scaler saved successfully in the 'models/' folder!")

if __name__ == "__main__":
    train()