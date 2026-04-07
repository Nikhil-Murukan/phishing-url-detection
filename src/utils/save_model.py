import pandas as pd
import xgboost as xgb
import joblib
import os

# Configuration
DATA_PATH = r"c:\Users\newgn\OneDrive\Desktop\phish\phish-killer\datasets\processed\nm-new.csv"
MODEL_SAVE_PATH = r"c:\Users\newgn\OneDrive\Desktop\phish\phish-killer\models\phish_model.pkl"
MAPPING_SAVE_PATH = r"c:\Users\newgn\OneDrive\Desktop\phish\phish-killer\models\category_mappings.pkl"

def main():
    print("Loading processed data...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH)
    
    # Drop non-feature columns
    drop_cols = ["url", "domain", "subdomain", "sld", "tld"]
    df = df.drop(columns=drop_cols, errors="ignore")
    
    # Identify categorical columns
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    
    category_mappings = {}
    for col in obj_cols:
        print(f"Encoding column: {col}")
        df[col] = df[col].astype("category")
        # Store mapping: category string to code
        category_mappings[col] = dict(enumerate(df[col].cat.categories))
        # Important: the model expects the codes
        df[col] = df[col].cat.codes

    X = df.drop(columns=['label'])
    y = df['label']

    print(f"Training XGBoost model on {len(df)} samples...")
    # Using parameters similar to the notebook
    model = xgb.XGBClassifier(
        n_estimators=500, # reduced for speed, notebook used 2000 with early stopping
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.9,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    model.fit(X, y)

    # Ensure models directory exists
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    
    print(f"Saving model to {MODEL_SAVE_PATH}...")
    joblib.dump(model, MODEL_SAVE_PATH)
    
    print(f"Saving category mappings to {MAPPING_SAVE_PATH}...")
    joblib.dump(category_mappings, MAPPING_SAVE_PATH)
    
    print("Model and mappings saved successfully!")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
