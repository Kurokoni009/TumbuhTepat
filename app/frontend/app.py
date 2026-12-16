import os
import pandas as pd
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000/analyze")

st.set_page_config(page_title="TumbuhTepat AI", layout="wide")
st.title("TumbuhTepat AI — Deteksi Kondisi Daun Tanaman")

files = st.file_uploader(
    "Unggah satu atau beberapa foto daun (JPG/PNG)",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

if files and st.button("Analisis Tanaman"):
    results = []
    progress = st.progress(0)
    for i, f in enumerate(files):
        resp = requests.post(
            BACKEND_URL,
            files={"file": (f.name, f.getvalue(), f.type)},
            timeout=30,
        )
        if resp.status_code == 200:
            results.append(resp.json())
        else:
            results.append({"filename": f.name, "label": "ERROR", "confidence": 0.0, "status": "Gagal", "recommendation": resp.text})
        progress.progress((i + 1) / len(files))

    df = pd.DataFrame(results)
    st.subheader("Ringkasan Hasil")
    st.dataframe(df, use_container_width=True)
    st.download_button("Unduh Hasil (CSV)", df.to_csv(index=False), "hasil_tumbuhtepat.csv", "text/csv")