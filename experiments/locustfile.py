import io
from PIL import Image
from locust import HttpUser, task, between

def make_sample_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(34, 139, 34)).save(buf, format="JPEG")
    return buf.getvalue()

SAMPLE_BYTES = make_sample_jpeg()

class PlantUser(HttpUser):
    wait_time = between(0.2, 0.8)

    @task
    def analyze_leaf(self):
        self.client.post(
            "/analyze",
            files={"file": ("leaf.jpg", SAMPLE_BYTES, "image/jpeg")},
        )
