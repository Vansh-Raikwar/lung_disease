"""
🫁 Lungs Disease Diagnosis — Streamlit App
Classifies chest X-ray images as COVID-19, Normal, or Pneumonia
using a custom CNN trained on the COVID/Pneumonia/Normal dataset.
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import cv2

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Lungs Disease Diagnosis · AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Hide default header/footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Hero Section */
    .hero-container {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        border-radius: 20px;
        padding: 3rem 2rem;
        margin-bottom: 2rem;
        text-align: center;
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hero-container::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(99,102,241,0.1) 0%, transparent 50%);
        animation: pulse-bg 6s ease-in-out infinite;
    }
    @keyframes pulse-bg {
        0%, 100% { transform: scale(1); opacity: 0.5; }
        50% { transform: scale(1.1); opacity: 1; }
    }
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #a78bfa, #818cf8, #6366f1, #4f46e5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        position: relative;
        z-index: 1;
    }
    .hero-subtitle {
        font-size: 1.15rem;
        color: #a5b4fc;
        font-weight: 300;
        letter-spacing: 0.5px;
        position: relative;
        z-index: 1;
    }

    /* Upload Area */
    .upload-section {
        background: linear-gradient(145deg, #1e1b4b, #1a1744);
        border: 2px dashed rgba(129,140,248,0.3);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    .upload-section:hover {
        border-color: rgba(129,140,248,0.6);
        box-shadow: 0 0 30px rgba(99,102,241,0.15);
    }

    /* Result Cards */
    .result-card {
        border-radius: 16px;
        padding: 1.8rem;
        text-align: center;
        position: relative;
        overflow: hidden;
        transition: transform 0.3s ease;
        animation: slideUp 0.6s ease-out;
    }
    .result-card:hover {
        transform: translateY(-4px);
    }
    @keyframes slideUp {
        from { opacity: 0; transform: translateY(30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .result-covid {
        background: linear-gradient(135deg, #7f1d1d, #991b1b);
        border: 1px solid rgba(239,68,68,0.3);
        box-shadow: 0 10px 40px rgba(239,68,68,0.15);
    }
    .result-normal {
        background: linear-gradient(135deg, #064e3b, #065f46);
        border: 1px solid rgba(16,185,129,0.3);
        box-shadow: 0 10px 40px rgba(16,185,129,0.15);
    }
    .result-pneumonia {
        background: linear-gradient(135deg, #78350f, #92400e);
        border: 1px solid rgba(245,158,11,0.3);
        box-shadow: 0 10px 40px rgba(245,158,11,0.15);
    }
    .result-label {
        font-size: 2rem;
        font-weight: 700;
        color: #fff;
        margin: 0.5rem 0;
    }
    .result-confidence {
        font-size: 3.2rem;
        font-weight: 800;
        color: #fff;
        margin: 0.5rem 0;
    }
    .result-emoji {
        font-size: 3.5rem;
    }

    /* Confidence Bars */
    .conf-bar-container {
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 0.5rem;
        border: 1px solid rgba(255,255,255,0.06);
    }
    .conf-label {
        display: flex;
        justify-content: space-between;
        margin-bottom: 8px;
        font-weight: 500;
    }
    .conf-bar-bg {
        background: rgba(255,255,255,0.08);
        border-radius: 8px;
        height: 12px;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 100%;
        border-radius: 8px;
        transition: width 1s ease;
        animation: fillBar 1.2s ease-out;
    }
    @keyframes fillBar {
        from { width: 0; }
    }
    .bar-covid { background: linear-gradient(90deg, #ef4444, #dc2626); }
    .bar-normal { background: linear-gradient(90deg, #10b981, #059669); }
    .bar-pneumonia { background: linear-gradient(90deg, #f59e0b, #d97706); }

    /* Info Cards */
    .info-card {
        background: linear-gradient(145deg, #1e1b4b, #1a1744);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(129,140,248,0.1);
        height: 100%;
    }
    .info-card h4 {
        color: #a5b4fc;
        font-weight: 600;
        margin-bottom: 0.8rem;
    }
    .info-card p {
        color: #94a3b8;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    /* Metric Cards */
    .metric-card {
        background: linear-gradient(145deg, rgba(99,102,241,0.08), rgba(99,102,241,0.03));
        border: 1px solid rgba(99,102,241,0.15);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #818cf8;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1744 100%);
    }
    [data-testid="stSidebar"] .stMarkdown p {
        color: #94a3b8;
    }

    /* Divider */
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(129,140,248,0.3), transparent);
        margin: 2rem 0;
    }

    /* Disclaimer */
    .disclaimer {
        background: rgba(245,158,11,0.08);
        border: 1px solid rgba(245,158,11,0.2);
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin-top: 2rem;
    }
    .disclaimer p {
        color: #fbbf24;
        font-size: 0.85rem;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)


# ─── Model Definition (must match notebook exactly) ──────────────────────────
class Net(nn.Module):
    """
    Custom CNN for 3-class chest X-ray classification.
    Architecture matches the Kaggle notebook training code.
    """

    def __init__(self, num_classes: int = 3):
        super(Net, self).__init__()

        # ── Input Block
        self.convolution_block1 = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=0, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(8),
        )
        self.pooling11 = nn.MaxPool2d(2, 2)

        # ── Conv Block 1
        self.convolution_block2 = nn.Sequential(
            nn.Conv2d(8, 20, kernel_size=3, padding=0, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(20),
        )
        self.pooling22 = nn.MaxPool2d(2, 2)

        self.convolution_block3 = nn.Sequential(
            nn.Conv2d(20, 10, kernel_size=1, padding=0, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(10),
        )
        self.pooling33 = nn.MaxPool2d(2, 2)

        # ── Conv Block 2
        self.convolution_block4 = nn.Sequential(
            nn.Conv2d(10, 20, kernel_size=3, padding=0, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(20),
        )
        self.convolution_block5 = nn.Sequential(
            nn.Conv2d(20, 32, kernel_size=1, padding=0, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(32),
        )
        self.convolution_block6 = nn.Sequential(
            nn.Conv2d(32, 10, kernel_size=3, padding=0, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(10),
        )

        # ── Conv Block 3
        self.convolution_block7 = nn.Sequential(
            nn.Conv2d(10, 10, kernel_size=1, padding=0, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(10),
        )
        self.convolution_block8 = nn.Sequential(
            nn.Conv2d(10, 14, kernel_size=3, padding=0, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(14),
        )
        self.convolution_block9 = nn.Sequential(
            nn.Conv2d(14, 16, kernel_size=3, padding=0, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(16),
        )

        # ── Output Block
        self.gap = nn.AdaptiveAvgPool2d(4)
        self.convolution_block_out = nn.Conv2d(
            in_channels=16, out_channels=num_classes,
            kernel_size=4, padding=0, bias=True,
        )

    def forward(self, x):
        x = self.convolution_block1(x)
        x = self.pooling11(x)
        x = self.convolution_block2(x)
        x = self.pooling22(x)
        x = self.convolution_block3(x)
        x = self.pooling33(x)
        x = self.convolution_block4(x)
        x = self.convolution_block5(x)
        x = self.convolution_block6(x)
        x = self.convolution_block7(x)
        x = self.convolution_block8(x)
        x = self.convolution_block9(x)
        x = self.gap(x)
        x = self.convolution_block_out(x)
        x = x.view(x.size(0), -1)
        return F.log_softmax(x, dim=1)


# ─── Caching: Load Model Once ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Load the trained model weights from disk."""
    model = Net(num_classes=3)
    model_path = os.path.join(os.path.dirname(__file__), "best_model.pth")
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


# ─── Preprocessing ───────────────────────────────────────────────────────────
IMG_SIZE = 224
CLASS_NAMES = ["COVID-19", "Normal", "Pneumonia"]
CLASS_KEYS = ["covid", "normal", "pneumonia"]
CLASS_EMOJIS = ["🦠", "✅", "🫁"]
CLASS_COLORS = ["#ef4444", "#10b981", "#f59e0b"]
CLASS_DESCRIPTIONS = [
    "COVID-19 detected — The X-ray shows patterns consistent with COVID-19 infection such as ground-glass opacities.",
    "Normal — The chest X-ray appears healthy with no significant abnormalities detected.",
    "Pneumonia detected — The X-ray shows patterns consistent with bacterial or viral pneumonia.",
]

inference_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict(model, image: Image.Image):
    """Run inference on a single PIL image. Returns class probabilities."""
    img_tensor = inference_transform(image).unsqueeze(0)  # (1, 3, 224, 224)
    with torch.no_grad():
        log_probs = model(img_tensor)
    probs = torch.exp(log_probs).squeeze().numpy()
    return probs


def generate_gradcam(model, image: Image.Image):
    """Generate a Grad-CAM heatmap for the predicted class."""
    img_tensor = inference_transform(image).unsqueeze(0)
    img_tensor.requires_grad_(True)

    # Hook into last conv block
    activations = {}
    gradients = {}

    def forward_hook(module, input, output):
        activations['value'] = output.detach()

    def backward_hook(module, grad_input, grad_output):
        gradients['value'] = grad_output[0].detach()

    target_layer = model.convolution_block9
    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    # Forward pass
    output = model(img_tensor)
    pred_class = output.argmax(dim=1).item()

    # Backward pass
    model.zero_grad()
    output[0, pred_class].backward()

    fh.remove()
    bh.remove()

    # Compute Grad-CAM
    grads = gradients['value']         # (1, C, H, W)
    acts = activations['value']        # (1, C, H, W)
    weights = grads.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)
    cam = F.relu((weights * acts).sum(dim=1, keepdim=True))  # (1, 1, H, W)
    cam = cam.squeeze().numpy()

    # Normalize
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()

    # Resize to original image size
    img_np = np.array(image.convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
    cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Overlay
    overlay = np.uint8(0.55 * heatmap + 0.45 * img_np)
    return overlay


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <span style="font-size: 3rem;">🫁</span>
        <h2 style="color: #a5b4fc; margin: 0.5rem 0 0 0; font-weight: 700;">
            Lung Diagnosis AI
        </h2>
        <p style="color: #6b7280; font-size: 0.85rem;">v1.0 · PyTorch CNN</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    st.markdown("### 🎯 About")
    st.markdown("""
    This app uses a **custom CNN** trained on chest X-ray images
    to classify lung conditions into three categories:

    - 🦠 **COVID-19**
    - ✅ **Normal**
    - 🫁 **Pneumonia**
    """)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    st.markdown("### 📊 Model Details")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">3</div>
            <div class="metric-label">Classes</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">224²</div>
            <div class="metric-label">Input</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">CNN</div>
            <div class="metric-label">Architecture</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">9</div>
            <div class="metric-label">Conv Blocks</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    st.markdown("### ⚙️ Settings")
    show_gradcam = st.toggle("Show Grad-CAM Heatmap", value=True)
    show_details = st.toggle("Show Detailed Probabilities", value=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; padding: 0.5rem 0;">
        <p style="color: #4b5563; font-size: 0.75rem;">
            Built with ❤️ using Streamlit & PyTorch
        </p>
    </div>
    """, unsafe_allow_html=True)


# ─── Main Content ─────────────────────────────────────────────────────────────

# Hero Section
st.markdown("""
<div class="hero-container">
    <div class="hero-title">Lungs Disease Diagnosis</div>
    <div class="hero-subtitle">
        AI-powered chest X-ray analysis · COVID-19 · Pneumonia · Normal
    </div>
</div>
""", unsafe_allow_html=True)

# Load Model
model = load_model()

# Upload Section
st.markdown("### 📤 Upload Chest X-Ray")
uploaded_file = st.file_uploader(
    "Upload a chest X-ray image (PNG, JPG, JPEG)",
    type=["png", "jpg", "jpeg"],
    help="Upload a frontal (PA/AP) chest X-ray image for analysis.",
    label_visibility="collapsed",
)

# Sample Images
st.markdown("")
use_sample = st.expander("🖼️ Or try with a sample image from the dataset", expanded=False)
with use_sample:
    sample_class = st.selectbox(
        "Select condition type:",
        ["COVID", "NORMAL", "PNEUMONIA"],
        index=0,
    )
    dataset_dir = os.path.join(os.path.dirname(__file__), "dataset", sample_class)
    if os.path.isdir(dataset_dir):
        sample_files = [f for f in os.listdir(dataset_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        if sample_files:
            sample_files.sort()
            selected_sample = st.selectbox(
                "Select an image:",
                sample_files[:20],  # Show first 20 for convenience
            )
            if st.button("🔍 Analyze Sample", use_container_width=True, type="primary"):
                sample_path = os.path.join(dataset_dir, selected_sample)
                uploaded_file = sample_path  # Use the path as a marker
    else:
        st.info("Dataset directory not found. Please upload an image instead.")

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# Process Image
if uploaded_file is not None:
    # Load image
    if isinstance(uploaded_file, str):
        image = Image.open(uploaded_file).convert("RGB")
    else:
        image = Image.open(uploaded_file).convert("RGB")

    # Run prediction
    probs = predict(model, image)
    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    pred_confidence = float(probs[pred_idx]) * 100

    # Results Layout
    col_img, col_result = st.columns([1, 1], gap="large")

    with col_img:
        st.markdown("#### 📷 Uploaded X-Ray")
        st.image(image, use_container_width=True, clamp=True)

        if show_gradcam:
            st.markdown("#### 🔥 Grad-CAM Attention Map")
            with st.spinner("Generating heatmap..."):
                try:
                    heatmap = generate_gradcam(model, image)
                    st.image(heatmap, use_container_width=True, clamp=True,
                             caption="Regions the model focused on for prediction")
                except Exception as e:
                    st.warning(f"Could not generate Grad-CAM: {e}")

    with col_result:
        # Main Result Card
        css_class = f"result-{CLASS_KEYS[pred_idx]}"
        st.markdown(f"""
        <div class="result-card {css_class}">
            <div class="result-emoji">{CLASS_EMOJIS[pred_idx]}</div>
            <div class="result-label">{pred_class}</div>
            <div class="result-confidence">{pred_confidence:.1f}%</div>
            <p style="color: rgba(255,255,255,0.7); font-size: 0.9rem; margin-top: 0.5rem;">
                {CLASS_DESCRIPTIONS[pred_idx]}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        # Confidence Bars
        if show_details:
            st.markdown("#### 📊 Class Probabilities")
            for i, (name, prob) in enumerate(zip(CLASS_NAMES, probs)):
                pct = float(prob) * 100
                bar_class = f"bar-{CLASS_KEYS[i]}"
                is_pred = "★ " if i == pred_idx else ""
                st.markdown(f"""
                <div class="conf-bar-container">
                    <div class="conf-label">
                        <span style="color: #e2e8f0;">{CLASS_EMOJIS[i]} {is_pred}{name}</span>
                        <span style="color: {CLASS_COLORS[i]}; font-weight: 600;">{pct:.1f}%</span>
                    </div>
                    <div class="conf-bar-bg">
                        <div class="conf-bar-fill {bar_class}" style="width: {pct}%;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
        <p>⚠️ <strong>Disclaimer:</strong> This tool is for educational and research purposes only.
        It is NOT a substitute for professional medical diagnosis. Always consult a qualified
        healthcare provider for medical decisions.</p>
    </div>
    """, unsafe_allow_html=True)

else:
    # Landing state - show info cards
    st.markdown("### 🧠 How It Works")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>📤 1. Upload</h4>
            <p>Upload a frontal chest X-ray image (PA or AP view) in PNG or JPG format.
            The image will be automatically resized and preprocessed.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>🔬 2. Analyze</h4>
            <p>Our custom CNN processes the image through 9 convolutional blocks
            with batch normalization and pooling to extract diagnostic features.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h4>📊 3. Results</h4>
            <p>Get instant classification results with confidence scores and a
            Grad-CAM heatmap showing which regions influenced the diagnosis.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    st.markdown("### 🏷️ Supported Conditions")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("""
        <div class="info-card" style="border-left: 3px solid #ef4444;">
            <h4>🦠 COVID-19</h4>
            <p>Detects patterns like ground-glass opacities and bilateral
            lung infiltrates commonly seen in COVID-19 pneumonia.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_b:
        st.markdown("""
        <div class="info-card" style="border-left: 3px solid #10b981;">
            <h4>✅ Normal</h4>
            <p>Identifies healthy chest X-rays with clear lung fields,
            normal cardiac silhouette, and no significant pathology.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_c:
        st.markdown("""
        <div class="info-card" style="border-left: 3px solid #f59e0b;">
            <h4>🫁 Pneumonia</h4>
            <p>Detects bacterial or viral pneumonia patterns including
            consolidation, air bronchograms, and lobar opacities.</p>
        </div>
        """, unsafe_allow_html=True)
