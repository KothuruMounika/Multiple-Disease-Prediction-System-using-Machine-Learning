"""
MediPredict AI v2.0 — Flask REST API
=====================================
Optional backend for serving predictions via HTTP API.
Frontend standalone.html works without this server.

Usage:
    python app.py
    curl -X POST http://localhost:5000/predict \
         -H "Content-Type: application/json" \
         -d '{"symptoms": ["fever", "headache", "body_muscle_aches"]}'
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import joblib, os, numpy as np

app = Flask(__name__)
CORS(app)

# ── Load all models at startup ──────────────────────────────────────
MODELS = {}
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

print("Loading MediPredict AI models...")
for fname in os.listdir(MODEL_DIR):
    if fname.endswith("_model.pkl"):
        name = fname.replace("_model.pkl", "")
        data = joblib.load(os.path.join(MODEL_DIR, fname))
        MODELS[name] = data
        print(f"  ✓ {name}")
print(f"  → {len(MODELS)} models loaded\n")


@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "name": "MediPredict AI v2.0",
        "version": "2.0.0",
        "diseases": len(MODELS),
        "total_symptoms": sum(len(m["symptoms"]) for m in MODELS.values()),
        "status": "running"
    })


@app.route("/diseases", methods=["GET"])
def diseases():
    return jsonify({
        name: {
            "symptoms": data["symptoms"],
            "source": data["source"],
            "category": data.get("category", "")
        }
        for name, data in MODELS.items()
    })


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json()
    if not body or "symptoms" not in body:
        return jsonify({"error": "Request body must include 'symptoms' array"}), 400

    selected = set(body["symptoms"])
    results = []

    for disease, data in MODELS.items():
        model = data["model"]
        sx_list = data["symptoms"]

        # Build feature vector
        vector = np.array([1 if s in selected else 0 for s in sx_list]).reshape(1, -1)
        prob = model.predict_proba(vector)[0][1]
        matched = [s for s in sx_list if s in selected]

        if prob >= 0.25:  # 25% threshold for inclusion
            results.append({
                "disease": disease,
                "probability": round(prob * 100, 1),
                "matched_symptoms": matched,
                "matched_count": len(matched),
                "total_symptoms": len(sx_list),
                "source": data["source"],
                "category": data.get("category", "")
            })

    results.sort(key=lambda x: x["probability"], reverse=True)

    return jsonify({
        "input_symptoms": list(selected),
        "total_input": len(selected),
        "predictions": results,
        "flagged_count": len(results)
    })


@app.route("/symptoms/<disease>", methods=["GET"])
def get_symptoms(disease):
    if disease not in MODELS:
        return jsonify({"error": f"Disease '{disease}' not found"}), 404
    data = MODELS[disease]
    return jsonify({
        "disease": disease,
        "symptoms": data["symptoms"],
        "count": len(data["symptoms"]),
        "source": data["source"]
    })


if __name__ == "__main__":
    print("Starting MediPredict AI Flask Server...")
    print("API docs: http://localhost:5000/")
    app.run(debug=True, host="0.0.0.0", port=5000)
