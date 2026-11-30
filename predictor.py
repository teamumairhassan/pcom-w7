"""Loads the trained model and predicts the 5 target values for one package."""
import os, warnings
import joblib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from features import build_features, TARGETS

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model", "model.joblib")
TABLE_PATH = os.path.join(HERE, "data", "package_table.csv")
N_BAG = 3


def make_model(seed=0):
    """Gradient-boosted trees (depth 4). Uses XGBoost if installed, otherwise scikit-learn."""
    try:
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.7,
                                colsample_bytree=0.3, random_state=seed, n_jobs=1)
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.05,
                                         subsample=0.7, max_features=0.3, random_state=seed)


def train_bundle():
    t = pd.read_csv(TABLE_PATH)
    feat_cols = [c for c in t.columns if c not in ["name"] + TARGETS]
    X = t[feat_cols].fillna(-1)
    models = {}
    for tcol in TARGETS[:4]:
        y = t[tcol].values
        models[tcol] = [make_model(s).fit(X, y) for s in range(N_BAG)] if y.sum() > 0 else None
    return {"feat_cols": feat_cols, "models": models}


_BUNDLE = None


def get_bundle():
    """Load model.joblib; if it cannot be loaded (e.g. library version mismatch) retrain from the table."""
    global _BUNDLE
    if _BUNDLE is None:
        try:
            _BUNDLE = joblib.load(MODEL_PATH)
        except Exception as e:
            print("Could not load saved model (%s); retraining from data/package_table.csv" % e)
            _BUNDLE = train_bundle()
    return _BUNDLE


def predict_df(df: pd.DataFrame) -> pd.DataFrame:
    """df = version records of one package (record schema). Returns 1 row with the 5 target columns."""
    b = get_bundle()
    df = df.drop(columns=[c for c in TARGETS + ["purl"] if c in df.columns])
    X = build_features(df).reindex(columns=b["feat_cols"]).replace([np.inf, -np.inf], np.nan).fillna(-1)
    out = {}
    for t in TARGETS[:4]:
        ms = b["models"][t]
        out[t] = float(np.clip(np.mean([m.predict(X)[0] for m in ms]), 0, None)) if ms else 0.0
    out[TARGETS[4]] = 0.0   # 'unknown' severity never occurs in the training data
    return pd.DataFrame([out])
