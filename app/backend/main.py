import asyncio
import os
import requests
from fastapi import FastAPI, File, UploadFile, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator

AI_SERVICE_URL = os.getenv("AI_SERVICE_URL", "http://127.0.0.1:8001/predict")
MAX_BYTES = 5 * 1024 * 1024
BATCH_SEMAPHORE = asyncio.Semaphore(4)

app = FastAPI(title="TumbuhTepat Backend API")
Instrumentator().instrument(app).expose(app)

def get_recommendation(label: str, confidence: float) -> dict:
    if confidence < 0.70:
        return {
            "status": "Perlu Pemeriksaan Ulang",
            "action": "Keyakinan model rendah. Ambil ulang foto daun dengan cahaya cukup dan fokus jelas.",
        }
    if label.endswith("healthy"):
        return {
            "status": "Sehat",
            "action": "Pertahankan jadwal penyiraman, pencahayaan, dan pemantauan rutin.",
        }
    return {
        "status": "Terindikasi Penyakit / Stres",
        "action": "Pisahkan daun terdampak, hindari penyiraman berlebih pada daun, dan cek gejala lanjutan.",
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=400, detail="Format harus JPG, PNG, atau WEBP")
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran file maksimal 5 MB")

    async with BATCH_SEMAPHORE:
        resp = requests.post(
            AI_SERVICE_URL,
            files={"file": (file.filename, raw, file.content_type)},
            timeout=30,
        )
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail="AI service error")

    data = resp.json()
    rec = get_recommendation(data["label"], data["confidence"])
    return {
        "filename": file.filename,
        "label": data["label"],
        "confidence": data["confidence"],
        "status": rec["status"],
        "recommendation": rec["action"],
    }