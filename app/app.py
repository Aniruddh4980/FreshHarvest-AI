from pathlib import Path
import time
import pandas as pd
from PIL import Image
import streamlit as st
import torch

from inference import analyze_produce_image, load_trained_model

st.set_page_config(
    page_title="FreshHarvest AI | Automated Produce Inspection",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom modern dark/clean conveyor-inspection UI styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #064e3b 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.4rem;
        text-align: center;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.18);
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #6ee7b7;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.55rem;
    }
    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #10b981;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 0 rgba(16, 185, 129, 0.7);
        animation: pulse 1.8s infinite;
    }
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
        100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    .hero-title {
        color: #f8fafc;
        font-size: 1.85rem;
        font-weight: 750;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 0.96rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .status-banner-fresh {
        background: rgba(16, 185, 129, 0.12);
        border-left: 5px solid #10b981;
        border-radius: 10px;
        padding: 0.95rem 1.2rem;
        margin-bottom: 1rem;
    }
    .status-banner-spoiled {
        background: rgba(239, 68, 68, 0.12);
        border-left: 5px solid #ef4444;
        border-radius: 10px;
        padding: 0.95rem 1.2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        text-align: center;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Pinned centered hero header card
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">
            <span class="pulse-dot"></span>
            CONVEYOR VISION ENGINE • GRAD-CAM EXPLAINABILITY
        </div>
        <h1 class="hero-title">FreshHarvest AI — Produce Freshness Inspector</h1>
        <p class="hero-sub">
            16-Class Fine-Grained Produce Classification &amp; Risk-Calibrated Spoilage Detection across 8 Produce Types
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Inspection Settings")
    arch = st.selectbox(
        "Backbone Architecture",
        options=["efficientnet_v2_s", "efficientnet_b0", "mobilenet_v3_large"],
        index=0,
        help="Select the trained backbone matching your saved checkpoint.",
    )
    default_weights = f"{arch}_best.pth"
    weights_path = st.text_input("Model Checkpoint (.pth)", value=default_weights)

    spoilage_threshold = st.slider(
        "Spoilage Decision Threshold P(Spoiled)",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05,
        help="Default 0.35 minimizes False Fresh escapes on high-complaint produce (Strawberries, Tomatoes, Mangoes).",
    )
    overlay_alpha = st.slider(
        "Grad-CAM Overlay Opacity",
        min_value=0.15,
        max_value=0.80,
        value=0.45,
        step=0.05,
    )

    st.divider()
    device_label = "CUDA GPU" if torch.cuda.is_available() else "CPU"
    st.caption(f"Compute Device: **{device_label}**")
    st.caption("Supported Produce: Banana, Lemon, Lulo, Mango, Orange, Strawberry, Tamarillo, Tomato")


@st.cache_resource(show_spinner="Loading PyTorch inspection model...")
def get_cached_model(path_str: str, architecture: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, target_layer = load_trained_model(path_str, arch=architecture, device=device)
    return model, target_layer, device

ROOT_DIR = Path(__file__).resolve().parents[1]
weights_file = ROOT_DIR / "app" / weights_path
if not weights_file.exists():
    st.warning(
        f"Checkpoint `{weights_path}` was not found in the current directory. "
        "Place your trained `.pth` weights file in the project root or update the path in the sidebar."
    )
    st.stop()

try:
    model, target_layer, device = get_cached_model(str(weights_file), arch)
except Exception as exc:
    st.error(f"Failed to load model checkpoint `{weights_path}` for `{arch}`: {exc}")
    st.stop()

uploaded_files = st.file_uploader(
    "Upload produce image(s) for real-time inspection & Grad-CAM localization",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload one or more produce images above to inspect freshness scores, sorting decisions, and Grad-CAM heatmaps.")
    st.stop()

selected_name = uploaded_files[0].name
if len(uploaded_files) > 1:
    selected_name = st.selectbox(
        "Select uploaded image to inspect in detail",
        options=[f.name for f in uploaded_files],
    )

active_file = next(f for f in uploaded_files if f.name == selected_name)
pil_img = Image.open(active_file)

t0 = time.perf_counter()
result = analyze_produce_image(
    pil_image=pil_img,
    model=model,
    target_layer=target_layer,
    device=device,
    spoilage_threshold=spoilage_threshold,
    overlay_alpha=overlay_alpha,
)
elapsed_ms = (time.perf_counter() - t0) * 1000.0

# Decision banner
if result["decision"] == "SPOILED":
    st.markdown(
        f"""
        <div class="status-banner-spoiled">
            <strong style="color:#fca5a5; font-size:1.1rem;">REJECT / DIVERT — SPOILED PRODUCE DETECTED</strong><br/>
            <span style="color:#e2e8f0;">
                Spoilage probability <b>{result['p_spoiled']:.1%}</b> exceeds threshold <b>{spoilage_threshold:.0%}</b>
                (Predicted class: <b>{result['predicted_class']}</b>).
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"""
        <div class="status-banner-fresh">
            <strong style="color:#6ee7b7; font-size:1.1rem;">PASS TO PACKING — FRESH PRODUCE VERIFIED</strong><br/>
            <span style="color:#e2e8f0;">
                Spoilage probability <b>{result['p_spoiled']:.1%}</b> is within threshold <b>{spoilage_threshold:.0%}</b>
                (Predicted class: <b>{result['predicted_class']}</b>).
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# KPI Row
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Produce Type</div><div class="metric-value">{result["detected_fruit"]}</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Top 16-Class</div><div class="metric-value">{result["predicted_class"]}</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">P(Spoiled)</div><div class="metric-value">{result["p_spoiled"]:.2%}</div></div>',
        unsafe_allow_html=True,
    )
with m4:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Inference + CAM</div><div class="metric-value">{elapsed_ms:.1f} ms</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

# Visual comparison: Original | Grad-CAM Overlay | Raw Activation Heatmap
v1, v2, v3 = st.columns(3)
with v1:
    st.image(result["resized_rgb"], caption="Input Crop (224×224 RGB)", use_container_width=True)
with v2:
    st.image(
        result["overlay_rgb"],
        caption=f"Grad-CAM Overlay (Target: {result['explained_class']})",
        use_container_width=True,
    )
with v3:
    st.image(result["heatmap_rgb"], caption="Spatial Activation Heatmap (Jet)", use_container_width=True)

st.divider()

# Detailed probabilities
c_left, c_right = st.columns([1.15, 1.0])
with c_left:
    st.subheader("Top-5 16-Class Predictions")
    df_top5 = pd.DataFrame(result["top5"])
    df_top5["probability"] = df_top5["probability"].map(lambda v: f"{v:.2%}")
    st.dataframe(df_top5, use_container_width=True, hide_index=True)

with c_right:
    st.subheader("Binary Risk Breakdown")
    df_bin = pd.DataFrame(
        {
            "State": ["Fresh (F_*)", "Spoiled (S_*)"],
            "Probability": [result["p_fresh"], result["p_spoiled"]],
        }
    ).set_index("State")
    st.bar_chart(df_bin)

if len(uploaded_files) > 1:
    st.divider()
    st.subheader("Batch Summary Across Uploaded Images")
    batch_rows = []
    for f in uploaded_files:
        f.seek(0)
        res = analyze_produce_image(
            pil_image=Image.open(f),
            model=model,
            target_layer=target_layer,
            device=device,
            spoilage_threshold=spoilage_threshold,
            overlay_alpha=overlay_alpha,
        )
        batch_rows.append(
            {
                "Filename": f.name,
                "Produce": res["detected_fruit"],
                "Predicted Class": res["predicted_class"],
                "P(Spoiled)": f"{res['p_spoiled']:.2%}",
                "Decision": res["decision"],
            }
        )
    st.dataframe(pd.DataFrame(batch_rows), use_container_width=True, hide_index=True)
