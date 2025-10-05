import os
import io
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler

MODEL_DIR = "/Users/azzah/Desktop/website/model/model files"

MODEL_CANDIDATES = [
    "ultra_tuned_lightgbm_model.pkl",
    "simple_lightgbm_model.pkl",
    "enhanced_lightgbm_model.pkl",
]

MODEL_FEATURES = [
    "koi_period", "koi_duration", "koi_depth", "koi_model_snr",
    "koi_prad", "koi_teq", "koi_insol", "koi_impact",
    "koi_steff", "koi_srad", "koi_slogg", "koi_time0bk",
]

def _count_comment_lines_from_fileobj(fileobj: io.BytesIO) -> int:
    pos = fileobj.tell()
    fileobj.seek(0)
    comment_lines = 0
    for raw in fileobj:
        try:
            line = raw.decode("utf-8", errors="ignore")
        except Exception:
            break
        if line.strip().startswith("#"):
            comment_lines += 1
        else:
            break
    fileobj.seek(pos)
    return comment_lines

def load_model_once():
    for name in MODEL_CANDIDATES:
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path):
            model = joblib.load(path)
            return model
    raise FileNotFoundError("No model .pkl found in model directory")

def _detect_format(df: pd.DataFrame):
    kepler_patterns = ["koi_", "kepid", "kepler"]
    tess_patterns = ["tic_", "ticid", "tess"]

    if any(any(p in c.lower() for p in kepler_patterns) for c in df.columns):
        return "kepler"
    if any(any(p in c.lower() for p in tess_patterns) for c in df.columns):
        return "tess"
    exo_patterns = ["period", "duration", "depth", "radius", "temperature", "disposition"]
    if any(any(p in c.lower() for p in exo_patterns) for c in df.columns):
        return "generic"
    return "unknown"

def _map_features(df: pd.DataFrame, format_type: str):
    mapping = {}

    if format_type == "kepler":
        for f in MODEL_FEATURES:
            if f in df.columns:
                mapping[f] = f
    elif format_type == "tess":
        tess_to_kepler = {
            "tic_period": "koi_period",
            "tic_duration": "koi_duration",
            "tic_depth": "koi_depth",
            "tic_snr": "koi_model_snr",
            "tic_radius": "koi_prad",
            "tic_teff": "koi_teq",
            "tic_insol": "koi_insol",
            "tic_impact": "koi_impact",
            "tic_stellar_teff": "koi_steff",
            "tic_stellar_radius": "koi_srad",
            "tic_stellar_logg": "koi_slogg",
            "tic_time0": "koi_time0bk",
        }
        for tess_col, kepler_col in tess_to_kepler.items():
            if tess_col in df.columns:
                mapping[kepler_col] = tess_col
    else:
        for mf in MODEL_FEATURES:
            key = mf.replace("koi_", "")
            matches = [c for c in df.columns if key in c.lower()]
            if matches:
                mapping[mf] = matches[0]

        if len(mapping) < 5:
            flexible = {
                "period": "koi_period", "duration": "koi_duration", "depth": "koi_depth",
                "snr": "koi_model_snr", "radius": "koi_prad", "temp": "koi_teq",
                "teff": "koi_teq", "insol": "koi_insol", "impact": "koi_impact",
                "stellar": "koi_steff", "logg": "koi_slogg", "time": "koi_time0bk",
            }
            for kw, mf in flexible.items():
                if mf not in mapping:
                    candidates = [c for c in df.columns if kw in c.lower()]
                    if candidates:
                        mapping[mf] = candidates[0]

    return mapping

def _prepare_features(df_input: pd.DataFrame, mapping: dict, expected_features: int):
    numeric_cols = df_input.select_dtypes(include=[np.number]).columns.tolist()
    X = pd.DataFrame()

    for mf, src in mapping.items():
        if src in df_input.columns:
            X[mf] = df_input[src]

    remaining = [c for c in numeric_cols if c not in mapping.values()]
    need = max(0, expected_features - len(X.columns))
    for i, col in enumerate(remaining[:need]):
        X[f"feature_{i+len(X.columns)}"] = df_input[col]

    while len(X.columns) < expected_features:
        X[f"feature_{len(X.columns)}"] = 0.0

    if len(X.columns) > expected_features:
        X = X.iloc[:, :expected_features]

    X = X.fillna(X.median(numeric_only=True))
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    return X, X_scaled

def _read_csv_from_fileobj(fileobj: io.BytesIO, max_rows: int | None = None) -> pd.DataFrame:
    pos = fileobj.tell()
    try:
        _ = _count_comment_lines_from_fileobj(fileobj)
        fileobj.seek(0)
        return pd.read_csv(fileobj, low_memory=False, comment="#", on_bad_lines="skip", nrows=max_rows)
    except Exception:
        fileobj.seek(pos)
        return pd.read_csv(fileobj, low_memory=False, on_bad_lines="skip", nrows=max_rows)

def predict_from_csv_fileobj(file_storage, model, max_rows: int | None = 50000):
    stream = io.BytesIO(file_storage.read())
    df_input = _read_csv_from_fileobj(stream, max_rows=max_rows)

    format_type = _detect_format(df_input)
    mapping = _map_features(df_input, format_type)

    if model is None:
        model = load_model_once()

    expected = getattr(model, "n_features_in_", None)
    if expected is None:
        raise RuntimeError("Model does not expose n_features_in_")

    X_raw, X_scaled = _prepare_features(df_input, mapping, expected)

    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)[:, 1]

    out = df_input.copy()
    out["ai_exoplanet_prediction"] = np.where(preds == 1, "EXOPLANET", "NOT_EXOPLANET")
    out["ai_confidence_score"] = probs
    out["ai_confidence_percentage"] = (probs * 100).round(2)
    out = out.sort_values("ai_confidence_score", ascending=False).reset_index(drop=True)

    total = len(out)
    predicted_exo = int((out["ai_exoplanet_prediction"] == "EXOPLANET").sum())
    high_conf = int((out["ai_confidence_percentage"] >= 80).sum())

    return {
        "summary": {
            "total_candidates": total,
            "predicted_exoplanets": predicted_exo,
            "high_confidence_predictions": high_conf,
            "format_detected": format_type,
            "features_mapped": len(mapping),
            "model_expected_features": expected,
        },
        "columns": list(out.columns),
        "rows": out.to_dict(orient="records"),
    }


