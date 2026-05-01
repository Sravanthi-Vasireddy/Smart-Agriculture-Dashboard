import os
import pickle

import numpy as np
import pandas as pd

from model import MODEL_PATH, ensure_model_and_data


CROP_PRICE_DATA = {
    "rice": {"yield_ton_per_acre": 1.4, "price_per_ton_inr": 22000, "cost_per_acre_inr": 14000},
    "maize": {"yield_ton_per_acre": 1.8, "price_per_ton_inr": 18500, "cost_per_acre_inr": 13000},
    "wheat": {"yield_ton_per_acre": 1.6, "price_per_ton_inr": 21000, "cost_per_acre_inr": 12500},
    "sugarcane": {"yield_ton_per_acre": 32.0, "price_per_ton_inr": 3200, "cost_per_acre_inr": 54000},
    "cotton": {"yield_ton_per_acre": 0.9, "price_per_ton_inr": 62000, "cost_per_acre_inr": 26000},
    "gram": {"yield_ton_per_acre": 0.8, "price_per_ton_inr": 59000, "cost_per_acre_inr": 18500},
}


def load_model_payload(model_path=MODEL_PATH):
    ensure_model_and_data()
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    with open(model_path, "rb") as f:
        payload = pickle.load(f)
    return payload


def get_top_3_predictions(input_data, model_path=MODEL_PATH):
    payload = load_model_payload(model_path=model_path)
    model = payload["model"]
    feature_cols = payload["feature_cols"]

    df_input = pd.DataFrame([input_data])[feature_cols]
    probabilities = model.predict_proba(df_input)[0]
    class_labels = np.array(model.classes_)

    top_indices = np.argsort(probabilities)[::-1][:3]
    results = [
        {
            "crop": class_labels[idx],
            "probability": float(probabilities[idx]),
            "confidence_pct": float(probabilities[idx] * 100),
        }
        for idx in top_indices
    ]
    return results


def estimate_profit(crop_name):
    crop_info = CROP_PRICE_DATA.get(crop_name)
    if not crop_info:
        return 0.0
    revenue = crop_info["yield_ton_per_acre"] * crop_info["price_per_ton_inr"]
    profit = revenue - crop_info["cost_per_acre_inr"]
    return float(profit)


def get_most_profitable_crop(predictions):
    if not predictions:
        return None, 0.0
    profits = [{"crop": item["crop"], "profit": estimate_profit(item["crop"])} for item in predictions]
    best = max(profits, key=lambda x: x["profit"])
    return best["crop"], float(best["profit"])


def soil_health_suggestions(n_value, ph_value):
    suggestions = []
    if n_value < 50:
        suggestions.append("Low Nitrogen detected: add nitrogen-rich fertilizer (e.g., urea or compost).")
    if ph_value < 6:
        suggestions.append("Soil is acidic: apply agricultural lime to raise pH.")
    if ph_value > 7.5:
        suggestions.append("Soil is alkaline: apply gypsum to improve soil condition.")

    if not suggestions:
        suggestions.append("Soil nutrients and pH look good for most crops.")

    return suggestions
