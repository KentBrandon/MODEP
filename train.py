import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
import joblib

if __name__ == "__main__":
    # --- DYNAMIC PATH LOGIC ---
    train_dir = os.environ.get("SM_CHANNEL_TRAIN", "/home/ec2-user/SageMaker/data_C_deployment/train")
    model_dir = os.environ.get("SM_MODEL_DIR", "/home/ec2-user/SageMaker/data_C_deployment/model")
    
    os.makedirs(model_dir, exist_ok=True)
    train_file = os.path.join(train_dir, "train.csv")
    
    if os.path.exists(train_file):
        df = pd.read_csv(train_file)
        X_train = df.drop("Credit_Score", axis=1)
        y_train = df["Credit_Score"]

        model = RandomForestClassifier(criterion="gini", max_depth=4, random_state=42)
        model.fit(X_train, y_train)
        
        joblib.dump(model, os.path.join(model_dir, 'model_C.joblib'))
        print("✅ Training complete.")
    else:
        print(f"❌ Error: {train_file} not found!")
