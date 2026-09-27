import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DISEASES, MODELS_DIR, SCALERS_DIR, get_feature_names

# Try to import joblib
try:
    import joblib
except ImportError:
    import pickle as joblib

# In-memory cache
_models = {}
_scalers = {}


def _load_model(disease_key):
    """Load trained model from disk."""
    if disease_key in _models:
        return _models[disease_key]
    model_path = os.path.join(MODELS_DIR, DISEASES[disease_key]['model_file'])
    if not os.path.exists(model_path):
        return None
    model = joblib.load(model_path)
    _models[disease_key] = model
    return model


def _load_scaler(disease_key):
    """Load fitted scaler from disk."""
    if disease_key in _scalers:
        return _scalers[disease_key]
    scaler_path = os.path.join(SCALERS_DIR, DISEASES[disease_key]['scaler_file'])
    if not os.path.exists(scaler_path):
        return None
    scaler = joblib.load(scaler_path)
    _scalers[disease_key] = scaler
    return scaler


def predict_disease(disease_key, input_data):
    """Make a prediction by loading model directly - no API needed."""
    try:
        time.sleep(0.8)

        model = _load_model(disease_key)
        if model is None:
            return {"error": f"Model file not found for {disease_key}. Make sure the .pkl files are in the models/ folder."}

        scaler = _load_scaler(disease_key)
        if scaler is None:
            return {"error": f"Scaler file not found for {disease_key}. Make sure the .pkl files are in the models/scalers/ folder."}

        feature_names = get_feature_names(disease_key)
        features = []
        for f in feature_names:
            if f in input_data:
                features.append(float(input_data[f]))
            else:
                features.append(0.0)

        features_array = np.array([features])
        scaled_features = scaler.transform(features_array)
        prediction = int(model.predict(scaled_features)[0])

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(scaled_features)[0]
            confidence = float(probabilities[prediction])
        else:
            confidence = 1.0

        return {
            "prediction": prediction,
            "confidence": confidence,
        }

    except Exception as e:
        return {"error": f"Prediction failed: {str(e)}"}
