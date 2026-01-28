from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import base64, cv2, numpy as np
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

app = Flask(__name__, static_folder="static")
CORS(app)

# Load model
model_path = hf_hub_download(
    repo_id="TommyNgx/YOLOv10-Fire-and-Smoke-Detection",
    filename="best.pt"
)
model = YOLO(model_path)

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/detect", methods=["POST"])
def detect():
    img = request.json["image"]
    img_bytes = base64.b64decode(img.split(",")[1])
    np_img = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    results = model(frame, conf=0.25)[0]

    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = results.names[int(box.cls[0])]
        conf = float(box.conf[0])

        detections.append({
            "label": label,
            "confidence": round(conf, 2),
            "x1": x1, "y1": y1,
            "x2": x2, "y2": y2
        })

    return jsonify(detections)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
