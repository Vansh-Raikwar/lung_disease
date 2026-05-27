"""
Vercel Serverless Function — Chest X-Ray Classification API
Uses ONNX Runtime for lightweight inference (no PyTorch needed).
"""

from http.server import BaseHTTPRequestHandler
import json
import io
import os
import numpy as np
from PIL import Image
import onnxruntime as ort

# ─── Constants ────────────────────────────────────────────
IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_NAMES = ["COVID-19", "Normal", "Pneumonia"]

# ─── Load ONNX Model (cached across invocations) ─────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'best_model.onnx')
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Replicate torchvision preprocessing:
    Resize(224) → CenterCrop(224) → ToTensor → Normalize(ImageNet)
    """
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')

    # Resize: scale shortest side to 224, keep aspect ratio
    w, h = img.size
    if w < h:
        new_w = IMG_SIZE
        new_h = int(h * IMG_SIZE / w)
    else:
        new_h = IMG_SIZE
        new_w = int(w * IMG_SIZE / h)
    img = img.resize((new_w, new_h), Image.BILINEAR)

    # Center crop to 224x224
    w, h = img.size
    left = (w - IMG_SIZE) // 2
    top = (h - IMG_SIZE) // 2
    img = img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))

    # To numpy, normalize
    arr = np.array(img, dtype=np.float32) / 255.0   # (224, 224, 3)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = arr.transpose(2, 0, 1)                     # (3, 224, 224)
    arr = np.expand_dims(arr, axis=0)                 # (1, 3, 224, 224)
    return arr


def predict(image_bytes: bytes) -> dict:
    """Run ONNX inference on raw image bytes."""
    input_tensor = preprocess_image(image_bytes)
    outputs = session.run(None, {input_name: input_tensor})
    log_probs = outputs[0][0]  # (3,)

    # Convert log_softmax → probabilities
    probs = np.exp(log_probs)
    probs = probs / probs.sum()  # Normalize just in case

    pred_idx = int(np.argmax(probs))
    return {
        'predicted_class': pred_idx,
        'class_name': CLASS_NAMES[pred_idx],
        'confidence': float(probs[pred_idx]),
        'probabilities': [float(p) for p in probs],
    }


def parse_multipart(body: bytes, content_type: str) -> bytes:
    """Simple multipart/form-data parser to extract file bytes."""
    # Extract boundary from content-type
    boundary = None
    for part in content_type.split(';'):
        part = part.strip()
        if part.startswith('boundary='):
            boundary = part.split('=', 1)[1].strip('"')
            break

    if not boundary:
        raise ValueError('No boundary found in multipart request')

    boundary_bytes = boundary.encode()
    parts = body.split(b'--' + boundary_bytes)

    for part in parts:
        if b'filename=' in part:
            # Find the double CRLF that separates headers from body
            header_end = part.find(b'\r\n\r\n')
            if header_end == -1:
                continue
            file_data = part[header_end + 4:]
            # Remove trailing \r\n-- if present
            if file_data.endswith(b'\r\n'):
                file_data = file_data[:-2]
            if file_data.endswith(b'--'):
                file_data = file_data[:-2]
            if file_data.endswith(b'\r\n'):
                file_data = file_data[:-2]
            return file_data

    raise ValueError('No file found in multipart data')


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            content_type = self.headers.get('Content-Type', '')

            if content_length == 0:
                self._send_error(400, 'No data received')
                return

            if content_length > 10 * 1024 * 1024:  # 10MB limit
                self._send_error(413, 'File too large (max 10MB)')
                return

            body = self.rfile.read(content_length)

            # Parse the file from the request
            if 'multipart/form-data' in content_type:
                image_bytes = parse_multipart(body, content_type)
            else:
                # Assume raw image bytes
                image_bytes = body

            # Validate it's a real image
            try:
                img = Image.open(io.BytesIO(image_bytes))
                img.verify()
            except Exception:
                self._send_error(400, 'Invalid image file')
                return

            # Run prediction
            result = predict(image_bytes)
            self._send_json(200, result)

        except ValueError as e:
            self._send_error(400, str(e))
        except Exception as e:
            self._send_error(500, f'Internal error: {str(e)}')

    def do_GET(self):
        """Health check endpoint."""
        self._send_json(200, {
            'status': 'ok',
            'model': 'Lungs Disease Diagnosis CNN',
            'classes': CLASS_NAMES,
        })

    def _send_json(self, status: int, data: dict):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def _send_error(self, status: int, message: str):
        self._send_json(status, {'error': message})

    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, GET, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
