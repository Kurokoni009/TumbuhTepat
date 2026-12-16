import hashlib
import os
import numpy as np
import tensorflow as tf
import mlflow
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download, HfApi
from datasets import load_dataset, get_dataset_split_names
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

REPO_ID = "rarfileexe/Plant-Disease-Detector"
MODEL_FILENAME = "model_4_mobilenet_finetuned.keras"
DATASET_ID = "BrandonFors/Plant-Diseases-PlantVillage-Dataset"
MAX_SAMPLES = 380

CLASS_NAMES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy", "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
    "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    os.makedirs("model/artifacts", exist_ok=True)
    api = HfApi()
    commit_sha = api.model_info(REPO_ID).sha
    ds_commit = api.dataset_info(DATASET_ID).sha

    model_path = hf_hub_download(repo_id=REPO_ID, filename=MODEL_FILENAME, local_dir="model/artifacts")
    model_sha256 = sha256_file(model_path)
    model = tf.keras.models.load_model(model_path, safe_mode=True)

    splits = get_dataset_split_names(DATASET_ID)
    target_split = "test" if "test" in splits else ("validation" if "validation" in splits else splits[0])
    ds = load_dataset(DATASET_ID, split=target_split)
    if MAX_SAMPLES:
        ds = ds.shuffle(seed=42).select(range(min(MAX_SAMPLES, len(ds))))

    ds_names = ds.features["label"].names if hasattr(ds.features["label"], "names") else None

    y_true, y_pred = [], []
    for item in ds:
        raw_lbl = int(item["label"])
        if ds_names:
            lbl_name = ds_names[raw_lbl]
            if lbl_name not in CLASS_NAMES:
                continue
            true_idx = CLASS_NAMES.index(lbl_name)
        else:
            true_idx = raw_lbl

        img = item["image"].convert("RGB").resize((224, 224))
        arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
        preds = model.predict(arr, verbose=0)[0]
        y_pred.append(int(np.argmax(preds)))
        y_true.append(true_idx)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay(cm).plot(ax=ax, include_values=False, colorbar=True)
    plt.title(f"Confusion Matrix - TumbuhTepat ({len(y_true)} sampel)")
    cm_path = "model/artifacts/confusion_matrix.png"
    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()

    mlflow.set_experiment("TumbuhTepat-Baseline")
    with mlflow.start_run(run_name="mobilenetv2-plantvillage-eval"):
        mlflow.log_params({
            "model_repo": REPO_ID,
            "model_file": MODEL_FILENAME,
            "model_commit": commit_sha,
            "model_sha256": model_sha256,
            "dataset": DATASET_ID,
            "dataset_commit": ds_commit,
            "split": target_split,
            "num_samples": len(y_true),
        })
        mlflow.log_metrics({
            "accuracy": acc,
            "macro_precision": prec,
            "macro_recall": rec,
            "macro_f1": f1,
        })
        mlflow.log_artifact(cm_path)

    print(f"Dataset        : {DATASET_ID} (commit: {ds_commit[:12]})")
    print(f"Split / Sampel : {target_split} / {len(y_true)} gambar")
    print(f"Accuracy       : {acc:.4f} ({acc*100:.2f}%)")
    print(f"Macro Precision: {prec:.4f}")
    print(f"Macro Recall   : {rec:.4f}")
    print(f"Macro F1-Score : {f1:.4f}")
    print(f"ConfusionMatrix: {cm_path}")

if __name__ == "__main__":
    main()
