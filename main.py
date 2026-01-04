import os
import urllib.request
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image

# =========================
# CONFIG
# =========================
MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://huggingface.co/kael0102/jenissampah/resolve/main/resnet50_waste_classification.keras"
)
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "resnet50_waste_classification.keras")
IMG_SIZE = (224, 224)

CLASS_NAMES = ['biological', 'glass', 'paper', 'plastic']

# =========================
# DOWNLOAD MODEL (JIKA BELUM ADA)
# =========================
os.makedirs(MODEL_DIR, exist_ok=True)

if not os.path.exists(MODEL_PATH):
    print("📥 Model tidak ditemukan, mulai download...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("✅ Model berhasil di-download")
    except Exception as e:
        print("❌ Gagal download model:", e)
        raise RuntimeError("Model gagal di-download")

# =========================
# LOAD MODEL
# =========================
print("📦 Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model siap digunakan")

# =========================
# FLASK APP
# =========================
app = Flask(__name__)
CORS(app)

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "API Klasifikasi Sampah Aktif 🚀",
        "model": "ResNet-50",
        "classes": CLASS_NAMES
    })

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "File tidak ditemukan"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Nama file kosong"}), 400

    temp_path = "temp.jpg"

    try:
        # Simpan file sementara
        file.save(temp_path)

        # Preprocessing
        img = image.load_img(temp_path, target_size=IMG_SIZE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        # Prediksi
        predictions = model.predict(img_array)
        predicted_index = int(np.argmax(predictions))
        confidence = float(np.max(predictions))

        return jsonify({
            "predicted_class": CLASS_NAMES[predicted_index],
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

# =========================
# RUN (LOCAL)
# =========================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
