"""
utils/serialization.py
Sérialisation / désérialisation des poids NumPy pour transport HTTP (JSON).
"""
import numpy as np
import json
import base64
import io


def weights_to_json(weights: dict) -> dict:
    """Convertit un dictionnaire de numpy arrays en JSON-sérialisable."""
    serialized = {}
    for key, val in weights.items():
        buf = io.BytesIO()
        np.save(buf, val)
        serialized[key] = base64.b64encode(buf.getvalue()).decode("utf-8")
    return serialized


def json_to_weights(data: dict) -> dict:
    """Restitue un dictionnaire de numpy arrays depuis JSON."""
    weights = {}
    for key, val in data.items():
        buf = io.BytesIO(base64.b64decode(val))
        weights[key] = np.load(buf, allow_pickle=False)
    return weights
