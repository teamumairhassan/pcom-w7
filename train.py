"""Train the final model on ALL packages in data/package_table.csv and save model/model.joblib."""
import os, joblib, warnings
warnings.filterwarnings("ignore")
from predictor import train_bundle, MODEL_PATH
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
b = train_bundle()
joblib.dump(b, MODEL_PATH)
print("saved", MODEL_PATH)
