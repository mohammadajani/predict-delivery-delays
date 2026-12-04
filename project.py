"""Generate, integrate, train, and serve the delivery delay model."""

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from werkzeug.serving import run_simple

BASE = ["distance_km", "traffic_index", "promised_minutes"]
WEATHER = ["temperature_c", "humidity_pct", "rainfall_mm"]
FEATURES = BASE + WEATHER
KEYS = ["region", "weather_hour"]


def generate(directory):
    rng = np.random.default_rng(42)
    directory.mkdir(parents=True, exist_ok=True)
    hours = pd.date_range("2025-01-01", periods=24 * 60, freq="h", tz="UTC")
    weather = pd.MultiIndex.from_product(
        [["North", "South", "West"], hours], names=KEYS
    ).to_frame(index=False)
    count = len(weather)
    rain = rng.random(count) < 0.28
    weather["rainfall_mm"] = np.where(rain, rng.gamma(2, 4, count), 0)
    weather["temperature_c"] = rng.normal(24, 5, count)
    weather["humidity_pct"] = np.clip(rng.normal(58 + 20 * rain, 10), 0, 100)
    weather[WEATHER] = weather[WEATHER].round(2)

    shipments = weather.sample(9000, replace=True, random_state=42).reset_index(drop=True)
    shipments["shipment_id"] = np.arange(1, len(shipments) + 1)
    shipments["dispatch_at"] = shipments["weather_hour"] + pd.to_timedelta(
        rng.integers(0, 60, len(shipments)), unit="min"
    )
    shipments["distance_km"] = rng.uniform(5, 95, len(shipments)).round(2)
    shipments["traffic_index"] = rng.uniform(0, 1, len(shipments)).round(3)
    nominal = 20 + 1.5 * shipments["distance_km"]
    shipments["promised_minutes"] = np.rint(nominal + 32).astype(int)
    actual = (nominal + 34 * shipments["traffic_index"]
              + 2.6 * shipments["rainfall_mm"] + rng.normal(0, 13, len(shipments)))
    shipments["actual_minutes"] = np.maximum(1, np.rint(actual)).astype(int)
    shipments[["shipment_id", "region", "dispatch_at", *BASE, "actual_minutes"]].to_csv(
        directory / "shipments.csv", index=False
    )

    # Simulate occasional API gaps after generating the shipment outcomes.
    available = weather.loc[rng.random(count) >= 0.03].copy()
    available["weather_hour"] = available["weather_hour"].map(pd.Timestamp.isoformat)
    app = Flask("mock_weather")

    @app.get("/v1/weather/<region>")
    def region_weather(region):
        return jsonify(available.loc[available["region"].eq(region)].to_dict("records"))

    records = []
    with app.test_client() as client:
        for region in weather["region"].unique():
            response = client.get(f"/v1/weather/{region}")
            if response.status_code != 200:
                raise RuntimeError(f"Weather API failed for {region}")
            records.extend(response.get_json())
    (directory / "weather_api.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def prepare(directory, output):
    shipments = pd.read_csv(directory / "shipments.csv")
    weather = pd.read_json(directory / "weather_api.json", convert_dates=False)
    shipments["dispatch_at"] = pd.to_datetime(shipments["dispatch_at"], utc=True)
    shipments["weather_hour"] = shipments["dispatch_at"].dt.floor("h")
    weather["weather_hour"] = pd.to_datetime(weather["weather_hour"], utc=True)
    data = shipments.merge(weather, on=KEYS, how="left", validate="many_to_one", indicator=True)
    if not data["shipment_id"].is_unique or data["actual_minutes"].isna().any():
        raise ValueError("Shipment IDs must be unique and outcomes must be present")
    data["late"] = data["actual_minutes"].gt(data["promised_minutes"]).astype(int)
    data.sort_values("dispatch_at").to_csv(output, index=False)
    return {"shipments": len(data), "weather_rows": len(weather),
            "weather_match_rate": float(data["_merge"].eq("both").mean())}


def train(source, output):
    data = pd.read_csv(source, parse_dates=["weather_hour"]).sort_values("weather_hour")
    cutoff = data.iloc[int(len(data) * 0.8)]["weather_hour"]
    train_data = data[data["weather_hour"] < cutoff]
    test_data = data[data["weather_hour"] >= cutoff]
    if any(split["late"].nunique() != 2 for split in (train_data, test_data)):
        raise ValueError("Both chronological splits must contain both classes")
    metrics = {
        "train_rows": len(train_data), "test_rows": len(test_data),
        "cutoff_utc": cutoff.isoformat(), "test_late_rate": float(test_data["late"].mean()),
        "models": {},
    }
    for name, columns, estimator in [
        ("Majority class", BASE, DummyClassifier(strategy="most_frequent")),
        ("Shipment only", BASE, RandomForestClassifier(
            n_estimators=100, min_samples_leaf=8, random_state=42)),
        ("Shipment + weather", FEATURES, RandomForestClassifier(
            n_estimators=100, min_samples_leaf=8, random_state=42)),
    ]:
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), estimator)
        model.fit(train_data[columns], train_data["late"])
        predictions = model.predict(test_data[columns])
        metrics["models"][name] = {
            "report": classification_report(test_data["late"], predictions,
                                            labels=[0, 1], output_dict=True, zero_division=0),
            "confusion": confusion_matrix(test_data["late"], predictions, labels=[0, 1]).tolist(),
        }

    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "model.joblib", compress=3)
    sample = test_data.dropna(subset=FEATURES)[FEATURES].iloc[0].to_dict()
    metrics["sample_request"] = sample
    metrics["sample_prediction"] = predict(model, sample)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def predict(model, payload):
    if not isinstance(payload, dict) or set(payload) != set(FEATURES):
        raise ValueError(f"Expected fields: {', '.join(FEATURES)}")
    for key, value in payload.items():
        if value is None and key in WEATHER:
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    frame = pd.DataFrame([payload], columns=FEATURES).astype(float)
    return {"late": int(model.predict(frame)[0]),
            "late_probability": float(model.predict_proba(frame)[0, 1])}


def create_app(model_path):
    model = joblib.load(model_path)
    app = Flask("delivery_delay")

    @app.route("/ping", methods=["GET", "POST"])
    def ping():
        return jsonify(status="ok")

    @app.post("/invocations")
    def invoke():
        try:
            return jsonify(predict(model, request.get_json(silent=True)))
        except ValueError as error:
            return jsonify(error=str(error)), 400

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["demo", "train", "serve"])
    parser.add_argument("--source", type=Path, default=Path("/opt/ml/input/data/training/prepared.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("/opt/ml/model"))
    args = parser.parse_args()
    if args.mode == "demo":
        directory = Path("data")
        generate(directory)
        print(prepare(directory, directory / "prepared.csv"))
        metrics = train(directory / "prepared.csv", Path("results"))
        with create_app(Path("results/model.joblib")).test_client() as client:
            assert client.get("/ping").status_code == 200
            response = client.post("/invocations", json=metrics["sample_request"])
            assert response.status_code == 200 and response.json == metrics["sample_prediction"]
            assert client.post("/invocations", json={}).status_code == 400
            print("Local inference smoke test:", response.json)
    elif args.mode == "train":
        train(args.source, args.model_dir)
    else:
        run_simple("0.0.0.0", 8080, create_app(args.model_dir / "model.joblib"), threaded=True)


if __name__ == "__main__":
    main()
