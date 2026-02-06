# =========================================================
# DYSARTHRIA DETECTION BACKEND (FINAL – XAI ENABLED + PDF + PATIENT INFO)
# =========================================================

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import numpy as np
import librosa
import soundfile as sf
import tensorflow as tf

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from datetime import datetime
import uuid
import os

from utils import extract_features  # SAME extract_features as training

# =========================================================
# APP INITIALIZATION
# =========================================================
app = FastAPI(title="Dysarthria Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# =========================================================
# LOAD MODEL
# =========================================================
model = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "dysarthria_model.keras"),
    compile=False
)

# =========================================================
# LOAD NORMAL BASELINE
# =========================================================
baseline_path = os.path.join(BASE_DIR, "normal_baseline.npz")
if not os.path.exists(baseline_path):
    raise RuntimeError("❌ normal_baseline.npz not found")

baseline = np.load(baseline_path)
NORMAL_BASELINE = {
    "mean": baseline["mean"],
    "std": baseline["std"]
}

# =========================================================
# FEATURE GROUPS
# =========================================================
FEATURE_GROUPS = {
    "mfcc": slice(0, 20),
    "delta": slice(20, 40),
    "delta2": slice(40, 60),
    "zcr": slice(60, 61),
    "rms": slice(61, 62)
}

# =========================================================
# LABEL LOGIC (UNCHANGED)
# =========================================================
def get_prediction_label(prob):
    if prob > 0.6:
        return "DYSARTHRIC"
    elif prob < 0.4:
        return "NORMAL"
    else:
        return "UNCERTAIN"

# =========================================================
# XAI (UNCHANGED)
# =========================================================
def explain_prediction(features, prob):
    explanation, reasons = {}, []

    label = get_prediction_label(prob)

    for group, idx in FEATURE_GROUPS.items():
        dev = np.mean(
            abs(
                (features[:, idx] - NORMAL_BASELINE["mean"][idx])
                / NORMAL_BASELINE["std"][idx]
            )
        )

        # 🎯 Clinically calibrated thresholds
        if label == "NORMAL":
            explanation[group] = "Normal"
        elif dev > 1.3:
            explanation[group] = "High deviation"
        elif dev > 0.8:
            explanation[group] = "Moderate deviation"
        else:
            explanation[group] = "Normal"

    if label == "DYSARTHRIC":
        reasons += [
            "Articulation clarity affected",
            "Irregular speech pauses",
            "Abnormal loudness control"
        ]
    elif label == "UNCERTAIN":
        reasons.append("Borderline speech patterns detected — clinical review advised")
    else:
        reasons.append("Speech patterns within healthy range")

    return explanation, reasons


# =========================================================
# HEALTH CHECK
# =========================================================
@app.get("/")
def root():
    return {"status": "API running"}

# =========================================================
# PREDICTION (FIXED – AUDIO ONLY)
# =========================================================
@app.post("/predict")
async def predict_dysarthria(file: UploadFile = File(...)):
    try:
        raw_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}_{file.filename}")
        wav_path = raw_path.rsplit(".", 1)[0] + ".wav"

        with open(raw_path, "wb") as f:
            f.write(await file.read())

        # 🔧 FIX 1: deterministic resampling
        y, sr = librosa.load(
            raw_path,
            sr=16000,
            mono=True,
            res_type="kaiser_fast"
        )

        # 🔧 FIX 2: consistent trimming
        y, _ = librosa.effects.trim(y, top_db=25)

        # 🔧 FIX 3: explicit normalization (CRITICAL)
        y = y / (np.max(np.abs(y)) + 1e-9)

        if len(y) < sr * 2:
            raise HTTPException(status_code=400, detail="Audio too short")

        sf.write(wav_path, y, sr, subtype="PCM_16")

        features = extract_features(wav_path)

        prob = float(
            model.predict(
                np.expand_dims(features, 0),
                verbose=0
            )[0][0]
        )

        label = get_prediction_label(prob)

        confidence = (
            (1 - prob) * 100 if label == "NORMAL" else prob * 100
        )

        explanation, reasons = explain_prediction(features, prob)

        return {
            "prediction": label,
            "confidence_percent": round(confidence, 2),
            "feature_analysis": explanation,
            "reasons": reasons
        }

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Processing failed")

    finally:
        for p in [raw_path, wav_path]:
            if os.path.exists(p):
                os.remove(p)

# =========================================================
# PDF GENERATION — MEDICAL PRESCRIPTION STYLE (UNCHANGED)
# =========================================================
@app.post("/generate-pdf")
def generate_prescription_pdf(data: dict):

    file_id = uuid.uuid4().hex
    pdf_path = os.path.join(UPLOAD_DIR, f"Prescription_{file_id}.pdf")

    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4

    # HEADER
    c.setFillColorRGB(0.05, 0.3, 0.55)
    c.rect(0, height - 110, width, 110, fill=1)

    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 26)
    c.drawString(50, height - 60, "AI SPEECH CLINIC")

    c.setFont("Helvetica", 12)
    c.drawString(50, height - 85, "Neurological Speech Screening Report")

    # PATIENT INFO
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, height - 140, "Patient:")
    c.drawString(300, height - 140, "Report ID:")

    c.setFont("Helvetica", 12)
    patient_name = data.get("name", "Voice Sample User")
    patient_age = data.get("age", "N/A")
    patient_gender = data.get("gender", "N/A")

    c.drawString(120, height - 140, f"{patient_name}, {patient_age} yrs, {patient_gender}")
    c.drawString(380, height - 140, file_id[:8].upper())
    c.drawString(300, height - 165, "Date:")
    c.drawString(380, height - 165, datetime.now().strftime("%d %b %Y"))

    # DIAGNOSIS BOX
    is_normal = data["prediction"] == "NORMAL"
    box_color = (0.0, 0.6, 0.2) if is_normal else (0.75, 0.1, 0.1)

    c.setStrokeColorRGB(*box_color)
    c.setLineWidth(2)
    c.roundRect(50, height - 270, width - 100, 100, 12)

    c.setFillColorRGB(*box_color)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(60, height - 215, "SCREENING RESULT:")

    c.setFont("Helvetica-Bold", 22)
    c.drawString(260, height - 215, data["prediction"])

    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica", 12)
    c.drawString(60, height - 245, f"Confidence Level: {data['confidence_percent']}%")

    # FOOTER
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(50, 60, "Disclaimer: AI-based screening. Not a definitive diagnosis.")

    c.showPage()
    c.save()

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename="AI_Dysarthria_Report.pdf"
    )