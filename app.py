import os
import io
import json
import threading

import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template

# Light-weight TFLite runtime (no full TensorFlow needed -> fits in 512 MB RAM)
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # max upload 10 MB

# ---- Load model, class names and advice database (once, at startup) ----
interpreter = Interpreter(model_path=os.path.join(BASE_DIR, "model", "agrivision.tflite"))
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]
interp_lock = threading.Lock()   # the interpreter is not thread-safe

with open(os.path.join(BASE_DIR, "model", "class_names.json"), encoding="utf-8") as f:
    class_names = json.load(f)

with open(os.path.join(BASE_DIR, "diseases.json"), encoding="utf-8") as f:
    diseases = json.load(f)

CONFIDENCE_THRESHOLD = 0.60   # below this we ask the user for a clearer photo


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return "ok"


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB").resize((224, 224))
    except Exception:
        return jsonify({"error": "Could not read this file as an image"}), 400

    arr = np.expand_dims(np.array(img, dtype="float32"), axis=0)

    with interp_lock:
        interpreter.set_tensor(input_details["index"], arr)
        interpreter.invoke()
        probs = interpreter.get_tensor(output_details["index"])[0].copy()

    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = []
    for i in top3_idx:
        cn = class_names[i]
        inf = diseases.get(cn, {})
        top3.append({
            "class": cn,
            "confidence": round(float(probs[i]) * 100, 1),
            "label": (inf.get("crop", "") + " - " + inf.get("disease", cn)).strip(),
            "label_hi": (inf.get("hi", {}).get("crop", "") + " - " + inf.get("hi", {}).get("disease", cn)).strip(),
        })

    best = class_names[top3_idx[0]]
    confidence = float(probs[top3_idx[0]])

    return jsonify({
        "class_name": best,
        "confidence": round(confidence * 100, 1),
        "low_confidence": confidence < CONFIDENCE_THRESHOLD,
        "top3": top3,
        "info": diseases.get(best, {}),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
