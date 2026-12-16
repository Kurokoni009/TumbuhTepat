# TumbuhTepat AI

Sistem Deteksi Penyakit Daun dan Rekomendasi Penanganan Tanaman Berbasis Pretrained MobileNetV2 (Self-Hosted AI Service) dengan orkestrasi Docker, Kubernetes (Minikube), MLflow, Prometheus, dan Grafana.

**Proyek Ujian Akhir Semester (UAS) — Sistem Operasi (Gasal 2026/2027)**  
Program Studi S1 Kecerdasan Artifisial, FMIPA, Universitas Negeri Surabaya (UNESA)

**Anggota Kelompok:**
- Randika Aria Baskara (`25032014075`)
- Narendra Farel Arivanto (`25032014021`)
- Nadhif Dafa Aditra (`25032014029`)

**Dosen Pengampu:** Harmon Prayogi, M.Sc.

---

## Arsitektur Sistem

Aplikasi memisahkan antarmuka, gateway/validasi, inferensi model, pencatatan eksperimen, dan pemantauan metrik ke dalam layanan terpisah:

| Layanan / Komponen | Teknologi | Peran Utama | Penempatan & Port |
| --- | --- | --- | --- |
| `plant-frontend` | Streamlit (Python 3.11) | Unggah foto daun tunggal/batch, tampilkan prediksi, peringatan confidence `< 70%`, ekspor CSV | Minikube (`NodePort 30501` → `8501`) |
| `plant-backend` | FastAPI, Uvicorn | Validasi file (maks. 5 MB), konkurensi `Semaphore(4)`, pemetaan rekomendasi JSON, `/metrics` | Minikube (`NodePort 31840` → `8000`) |
| `plant-ai-service` | FastAPI, TensorFlow CPU, MobileNetV2 | Preprocessing RGB `224×224`, inferensi 38 kelas penyakit daun, `/metrics`, HPA `1–3` replika | Minikube (`ClusterIP 8001`) |
| `mlflow-server` | MLflow `v2.17.2` | Experiment tracking, parameter, metrik evaluasi, artefak `confusion_matrix.png` | Minikube (`ClusterIP 5000`, PVC `1Gi`) |
| `prometheus` & `grafana` | Prometheus `v2.54.1`, Grafana `11.2.2` | Scraping `/metrics` (interval 5 detik) dan dashboard Request Count, Latency, Error Rate | Docker Compose (`9090`, `3000`) |

---

## Struktur Repository

```text
.
├── app/
│   ├── ai-service/        # Layanan inferensi FastAPI + MobileNetV2
│   ├── backend/           # API gateway FastAPI + rekomendasi penanganan
│   └── frontend/          # Antarmuka web Streamlit
├── docker/
│   ├── Dockerfile.ai
│   ├── Dockerfile.backend
│   ├── Dockerfile.frontend
│   ├── Dockerfile.prometheus
│   └── compose.yaml       # Uji integrasi lokal & stack monitoring
├── k8s/
│   ├── configmap.yaml     # Konfigurasi URL antar-service (tumbuhtepat-config)
│   ├── ai-service.yaml    # Deployment, Service, dan HPA plant-ai-service
│   ├── backend.yaml       # Deployment & Service plant-backend
│   ├── frontend.yaml      # Deployment & Service plant-frontend
│   └── mlflow.yaml        # Deployment, Service, dan PVC mlflow-pvc
├── mlops/
│   └── prometheus/        # Konfigurasi scraping Prometheus
├── model/
│   ├── artifacts/         # confusion_matrix.png
│   └── verify_and_eval.py # Script evaluasi PlantVillage + logging MLflow
├── experiments/
│   └── locustfile.py      # Script uji beban Locust
├── docs/
│   └── Laporan_Akhir_TumbuhTepat_AI.docx
├── Makefile
└── LICENSE
```

---

## Model AI & Evaluasi (MLflow)

- **Model:** [`rarfileexe/Plant-Disease-Detector`](https://huggingface.co/rarfileexe/Plant-Disease-Detector) (`model_4_mobilenet_finetuned.keras`, lisensi MIT, commit `b84fad67ce0de5c092e0a086689d60cfcc4072ec`)
- **Dataset Benchmark:** [`BrandonFors/Plant-Diseases-PlantVillage-Dataset`](https://huggingface.co/datasets/BrandonFors/Plant-Diseases-PlantVillage-Dataset) (Parquet, commit `96bdc27bd804297b76f373cba1c935e52076e107`, `380` sampel uji deterministik `seed=42` pada `38` kelas)
- **Hasil Evaluasi (`mobilenetv2-plantvillage-eval`):**
  - **Accuracy:** `98.68%` (`0.9868`)
  - **Macro Precision:** `0.9859`
  - **Macro Recall:** `0.9877`
  - **Macro F1-Score:** `0.9860`

---

## Cara Menjalankan

### 1. Uji Integrasi Lokal dengan Docker Compose
```bash
cd docker
docker compose up -d
docker compose ps
```
Layanan monitoring dapat diakses di:
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`

### 2. Orkestrasi Kubernetes (Minikube)
Pastikan Minikube aktif dengan `metrics-server` enabled (`minikube addons enable metrics-server`):
```bash
kubectl apply -f k8s/
kubectl get pods,svc,hpa,pvc,cm
```
Akses aplikasi web melalui NodePort (`http://<minikube-ip>:30501` atau `minikube service plant-frontend --url`).

### 3. Evaluasi Model & Tracking MLflow
```bash
python3 model/verify_and_eval.py
```

### 4. Uji Beban (Locust)
Jalankan port-forward ke backend terlebih dahulu:
```bash
kubectl port-forward svc/plant-backend 8000:8000
```
Lalu jalankan Locust dari root repository:
```bash
locust -f experiments/locustfile.py --headless -u 10 -r 10 -t 60s --host http://localhost:8000
```

---

## Ringkasan Hasil Uji Beban & Analisis Sistem Operasi

| Skenario (`plant-ai-service`) | Konfigurasi | Locust Awal (v3) | CPU Rata-Rata Cgroup | CPU Throttling (`cpu.stat`) | Restart / OOMKilled |
| --- | --- | --- | --- | --- | --- |
| **Skenario A** | `500m` / `512Mi`, 10u, 60s | `137` req, `2,32` RPS, p50 `4.600 ms`, `27,01%` fail | `495,8m` | `83,15%` (`592/712` periode) | `0` / Tidak ada |
| **Skenario B** | `1000m` / `1Gi`, 10u, 60s | `231` req, `3,88` RPS, p50 `2.000 ms`, `0,00%` fail | `976,2m` | `80,60%` (`565/701` periode) | `0` / Tidak ada |
| **Skenario C** | `2000m` / `2Gi` + HPA `1–3`, 15u, 90s | `756` req, `8,43` RPS, p50 `1.500 ms`, `23,81%` fail | `2.029,2m` total 3 replika | `3,93%` agregat (`66/1.680` periode) | `0` / Tidak ada |

Pembatasan kuota CPU melalui cgroups menyebabkan CPU throttling tinggi pada single-replica berlimit ketat (Skenario A dan B), sedangkan penambahan kuota CPU serta penskalaan horizontal otomatis oleh HPA ke 3 replika pada Skenario C menurunkan throttling secara signifikan hingga `3,93%` tanpa terjadi `OOMKilled`.
