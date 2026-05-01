import os
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


DATA_PATH = "crop_data.csv"
MODEL_PATH = "model.pkl"


@dataclass(frozen=True)
class CropProfile:
    n_range: tuple
    p_range: tuple
    k_range: tuple
    temp_range: tuple
    humidity_range: tuple
    ph_range: tuple
    rainfall_range: tuple


def _crop_profiles():
    return {
        "rice": CropProfile((70, 140), (35, 90), (35, 80), (22, 34), (70, 95), (5.0, 6.8), (150, 320)),
        "maize": CropProfile((50, 110), (30, 70), (20, 55), (18, 32), (50, 78), (5.5, 7.5), (60, 160)),
        "wheat": CropProfile((40, 90), (20, 60), (20, 55), (10, 25), (40, 70), (6.0, 7.8), (40, 120)),
        "sugarcane": CropProfile((90, 180), (40, 90), (60, 130), (22, 38), (60, 85), (6.0, 8.0), (120, 280)),
        "cotton": CropProfile((55, 120), (25, 60), (25, 70), (21, 35), (45, 75), (6.0, 8.2), (50, 130)),
        "gram": CropProfile((20, 65), (25, 60), (15, 45), (15, 30), (35, 65), (6.0, 8.0), (30, 90)),
    }


def generate_synthetic_dataset(num_rows=600, output_path=DATA_PATH, random_state=42):
    np.random.seed(random_state)
    profiles = _crop_profiles()
    crops = list(profiles.keys())
    rows_per_crop = max(1, num_rows // len(crops))
    rows = []

    for crop in crops:
        profile = profiles[crop]
        for _ in range(rows_per_crop):
            rows.append(
                {
                    "N": np.random.randint(profile.n_range[0], profile.n_range[1] + 1),
                    "P": np.random.randint(profile.p_range[0], profile.p_range[1] + 1),
                    "K": np.random.randint(profile.k_range[0], profile.k_range[1] + 1),
                    "temperature": np.round(np.random.uniform(*profile.temp_range), 2),
                    "humidity": np.round(np.random.uniform(*profile.humidity_range), 2),
                    "pH": np.round(np.random.uniform(*profile.ph_range), 2),
                    "rainfall": np.round(np.random.uniform(*profile.rainfall_range), 2),
                    "crop": crop,
                }
            )

    # Add extra rows if division leaves remainder.
    while len(rows) < num_rows:
        crop = np.random.choice(crops)
        profile = profiles[crop]
        rows.append(
            {
                "N": np.random.randint(profile.n_range[0], profile.n_range[1] + 1),
                "P": np.random.randint(profile.p_range[0], profile.p_range[1] + 1),
                "K": np.random.randint(profile.k_range[0], profile.k_range[1] + 1),
                "temperature": np.round(np.random.uniform(*profile.temp_range), 2),
                "humidity": np.round(np.random.uniform(*profile.humidity_range), 2),
                "pH": np.round(np.random.uniform(*profile.ph_range), 2),
                "rainfall": np.round(np.random.uniform(*profile.rainfall_range), 2),
                "crop": crop,
            }
        )

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    return df


def train_and_save_model(
    data_path=DATA_PATH,
    model_path=MODEL_PATH,
    test_size=0.2,
    random_state=42,
):
    if not os.path.exists(data_path):
        generate_synthetic_dataset(output_path=data_path, random_state=random_state)

    df = pd.read_csv(data_path)
    feature_cols = ["N", "P", "K", "temperature", "humidity", "pH", "rainfall"]
    x = df[feature_cols]
    y = df["crop"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = RandomForestClassifier(n_estimators=300, random_state=random_state)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    payload = {
        "model": model,
        "feature_cols": feature_cols,
        "classes": list(model.classes_),
    }

    with open(model_path, "wb") as f:
        pickle.dump(payload, f)

    return payload, accuracy


def ensure_model_and_data():
    if not os.path.exists(DATA_PATH):
        generate_synthetic_dataset(output_path=DATA_PATH)
    if not os.path.exists(MODEL_PATH):
        train_and_save_model(data_path=DATA_PATH, model_path=MODEL_PATH)


if __name__ == "__main__":
    ensure_model_and_data()
    train_and_save_model()
