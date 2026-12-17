from __future__ import annotations

import hashlib
import html
import io
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from inference import analyze_produce_image, load_trained_model


# -----------------------------------------------------------------------------
# Page configuration and visual system
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FreshHarvest AI | Produce Quality Console",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --fh-ink: #142421;
        --fh-muted: #63736f;
        --fh-green: #137a5a;
        --fh-green-dark: #0b4b3b;
        --fh-green-soft: #e7f4ee;
        --fh-canvas: #f3f7f5;
        --fh-border: #dfe9e4;
        --fh-card: #ffffff;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 82% 0%, rgba(185, 225, 204, 0.25), transparent 27rem),
            var(--fh-canvas);
        color: var(--fh-ink);
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }

    .block-container {
        max-width: 1450px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102b25 0%, #123b30 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    [data-testid="stSidebar"] * { color: #eaf4ef; }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] small {
        color: #afc8bd !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] input {
        background: rgba(255,255,255,0.09) !important;
        border-color: rgba(255,255,255,0.16) !important;
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] [data-baseweb="slider"] div[role="slider"] {
        background: #9fe0bd;
        border-color: #9fe0bd;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.15);
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--fh-ink);
        letter-spacing: -0.035em;
    }
    h2 { font-size: 1.28rem !important; font-weight: 800 !important; }
    h3 { font-size: 1.02rem !important; font-weight: 750 !important; }
    p, label { color: var(--fh-ink); }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding: 0.35rem 0 1.35rem 0;
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 2.55rem;
        height: 2.55rem;
        border-radius: 0.85rem;
        background: linear-gradient(145deg, #b9f0d1, #5bc58e);
        color: #103e2f !important;
        font-size: 1.35rem;
        box-shadow: 0 8px 20px rgba(0,0,0,0.18);
    }
    .brand-name {
        color: #f5fbf7;
        font-family: 'Manrope', sans-serif;
        font-size: 1.02rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .brand-sub {
        color: #a9c8ba;
        font-size: 0.72rem;
        margin-top: 0.18rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.9rem 2rem;
        margin-bottom: 1.35rem;
        border: 1px solid rgba(166, 213, 188, 0.55);
        border-radius: 1.35rem;
        background: linear-gradient(115deg, #102e27 0%, #155641 62%, #23865e 100%);
        box-shadow: 0 16px 40px rgba(21, 75, 56, 0.13);
    }
    .hero::after {
        content: '';
        position: absolute;
        width: 19rem;
        height: 19rem;
        right: -5rem;
        top: -9rem;
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 50%;
        box-shadow: 0 0 0 2.2rem rgba(255,255,255,0.035), 0 0 0 4.5rem rgba(255,255,255,0.025);
        pointer-events: none;
    }
    .hero-kicker {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        color: #b9efd0;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .hero-kicker-dot {
        width: 0.48rem;
        height: 0.48rem;
        border-radius: 50%;
        background: #80e4a9;
        box-shadow: 0 0 0 0.25rem rgba(128,228,169,0.13);
    }
    .hero h1 {
        color: #ffffff !important;
        font-size: clamp(1.7rem, 3vw, 2.35rem) !important;
        font-weight: 800 !important;
        margin: 0;
        line-height: 1.15;
    }
    .hero p {
        max-width: 47rem;
        color: #d1e8dc !important;
        font-size: 0.96rem;
        margin: 0.65rem 0 0 0;
        line-height: 1.55;
    }
    .hero-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 1.1rem;
    }
    .hero-chip {
        color: #e2f5e9;
        background: rgba(255,255,255,0.10);
        border: 1px solid rgba(255,255,255,0.16);
        padding: 0.34rem 0.68rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
    }

    .section-heading {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        margin: 0.35rem 0 0.2rem 0;
        color: var(--fh-ink);
        font-family: 'Manrope', sans-serif;
        font-size: 1.06rem;
        font-weight: 800;
        letter-spacing: -0.025em;
    }
    .section-subtitle {
        color: var(--fh-muted);
        font-size: 0.83rem;
        margin: 0 0 0.85rem 0;
    }
    .section-icon {
        display: inline-grid;
        place-items: center;
        height: 1.75rem;
        width: 1.75rem;
        background: var(--fh-green-soft);
        color: var(--fh-green);
        border-radius: 0.55rem;
        font-size: 0.88rem;
    }

    .upload-note {
        padding: 0.9rem 1rem;
        border: 1px dashed #a9cbbb;
        border-radius: 0.9rem;
        background: rgba(255,255,255,0.68);
        color: var(--fh-muted);
        font-size: 0.82rem;
        margin-bottom: 0.75rem;
    }
    [data-testid="stFileUploader"] section {
        border: 1.5px dashed #a8c9b8;
        border-radius: 1rem;
        background: rgba(255,255,255,0.78);
        padding: 0.8rem;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #3a9d72;
        background: #ffffff;
    }
    [data-testid="stFileUploader"] button {
        border-radius: 0.65rem;
        border: 1px solid #b6d7c5;
        background: #edf7f1;
        color: #155b42;
        font-weight: 700;
    }

    .decision-card {
        display: flex;
        align-items: flex-start;
        gap: 0.9rem;
        padding: 1.05rem 1.2rem;
        margin: 0.4rem 0 1rem 0;
        border-radius: 1rem;
        border: 1px solid;
    }
    .decision-card.fresh {
        background: linear-gradient(110deg, #e7f7ee, #f4fbf6);
        border-color: #b8e3c8;
    }
    .decision-card.spoiled {
        background: linear-gradient(110deg, #fff0ed, #fff8f6);
        border-color: #f3c2b9;
    }
    .decision-icon {
        display: grid;
        place-items: center;
        min-width: 2.45rem;
        height: 2.45rem;
        border-radius: 0.8rem;
        font-size: 1.15rem;
        font-weight: 800;
    }
    .fresh .decision-icon { background: #d0efdc; color: #176a43; }
    .spoiled .decision-icon { background: #ffe0d9; color: #a83b2b; }
    .decision-title {
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 1.02rem;
        margin: 0.02rem 0 0.2rem 0;
    }
    .fresh .decision-title { color: #145c3c; }
    .spoiled .decision-title { color: #9e3427; }
    .decision-copy { color: #52645e; font-size: 0.84rem; line-height: 1.5; }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--fh-border);
        border-radius: 0.95rem;
        padding: 0.9rem 1rem;
        box-shadow: 0 4px 15px rgba(20, 55, 42, 0.035);
    }
    [data-testid="stMetricLabel"] p {
        color: #71817b !important;
        font-size: 0.72rem !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 700 !important;
    }
    [data-testid="stMetricValue"] {
        color: #173e31 !important;
        font-family: 'Manrope', sans-serif;
        font-size: 1.45rem !important;
        font-weight: 800 !important;
    }

    .visual-panel {
        padding: 0.8rem;
        border: 1px solid var(--fh-border);
        border-radius: 1rem;
        background: #ffffff;
        height: 100%;
    }
    .visual-label {
        color: #42564e;
        font-size: 0.79rem;
        font-weight: 800;
        margin: 0 0 0.55rem 0.1rem;
    }
    .visual-caption {
        color: #7a8983;
        font-size: 0.72rem;
        margin: 0.45rem 0.1rem 0.1rem 0.1rem;
    }

    .info-card {
        background: #ffffff;
        border: 1px solid var(--fh-border);
        border-radius: 1rem;
        padding: 1rem 1.05rem;
        height: 100%;
    }
    .info-card-title {
        color: #263f35;
        font-family: 'Manrope', sans-serif;
        font-size: 0.91rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }
    .info-card-copy {
        color: #71817b;
        font-size: 0.78rem;
        line-height: 1.5;
    }
    .sidebar-foot {
        margin-top: 1.2rem;
        padding: 0.85rem;
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 0.8rem;
        color: #c3d9ce;
        font-size: 0.75rem;
        line-height: 1.55;
    }

    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.35rem;
        border-bottom: 1px solid var(--fh-border);
    }
    [data-testid="stTabs"] button[role="tab"] {
        border-radius: 0.7rem 0.7rem 0 0;
        color: #64756e;
        font-weight: 700;
        padding: 0.65rem 0.95rem;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #126447;
        background: #e7f4ed;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--fh-border);
        border-radius: 0.85rem;
        overflow: hidden;
    }
    div.stButton > button {
        border-radius: 0.7rem;
        font-weight: 700;
    }
    [data-testid="stAlert"] { border-radius: 0.8rem; }

    @media (max-width: 768px) {
        .block-container { padding-top: 1rem; }
        .hero { padding: 1.4rem 1.25rem; }
        .hero h1 { font-size: 1.6rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker"><span class="hero-kicker-dot"></span> AI quality control · computer vision</div>
        <h1>FreshHarvest AI</h1>
        <p>Produce freshness inspection with fine-grained classification, spoilage-risk scoring,
        and Grad-CAM visual explainability.</p>
        <div class="hero-meta">
            <span class="hero-chip">8 produce types</span>
            <span class="hero-chip">16 freshness classes</span>
            <span class="hero-chip">Grad-CAM localization</span>
            <span class="hero-chip">Batch inspection</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Sidebar controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">🍃</div>
            <div>
                <div class="brand-name">FreshHarvest</div>
                <div class="brand-sub">Vision QA console</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Inspection settings")
    arch = st.selectbox(
        "Backbone architecture",
        options=["efficientnet_v2_s", "efficientnet_b0", "mobilenet_v3_large"],
        index=0,
        help="Choose the architecture that matches the checkpoint you trained.",
    )
    default_weights = f"{arch}_best.pth"
    weights_path = st.text_input(
        "Model checkpoint",
        value=default_weights,
        help="Path to the trained .pth file. You can use an absolute path or a path relative to the project.",
    )

    st.markdown("---")
    st.markdown("### Decision calibration")
    spoilage_threshold = st.slider(
        "Spoilage threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05,
        help="Images at or above this spoiled probability are classified as SPOILED.",
        format="%.2f",
    )
    overlay_alpha = st.slider(
        "Grad-CAM overlay opacity",
        min_value=0.15,
        max_value=0.80,
        value=0.45,
        step=0.05,
        format="%.2f",
    )

    st.markdown("---")
    device_label = "CUDA GPU" if torch.cuda.is_available() else "CPU"
    st.markdown(
        f"<div class='sidebar-foot'><b>Compute device</b><br>⚡ {device_label}<br><br>"
        "<b>Supported produce</b><br>Banana · Lemon · Lulo · Mango · Orange · Strawberry · Tamarillo · Tomato</div>",
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Checkpoint resolution and model cache
# -----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]


def resolve_checkpoint(raw_path: str) -> Path:
    """Resolve absolute, working-directory, and project app/ checkpoint paths."""
    supplied = Path(raw_path).expanduser()
    if supplied.is_absolute():
        return supplied.resolve()

    candidates = [
        Path.cwd() / supplied,
        ROOT_DIR / supplied,
        ROOT_DIR / "app" / supplied,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    # Keep the original project convention as the final expected location.
    return (ROOT_DIR / "app" / supplied).resolve()


@st.cache_resource(show_spinner=False)
def get_cached_model(path_str: str, architecture: str, modified_ns: int):
    """Load one model per checkpoint/architecture version."""
    del modified_ns  # Included in the cache key so replacing weights triggers a reload.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, target_layer = load_trained_model(path_str, arch=architecture, device=device)
    return model, target_layer, device


# -----------------------------------------------------------------------------
# Upload area
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="section-heading"><span class="section-icon">↑</span> Upload produce images</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="section-subtitle">Add one image for a detailed inspection or multiple images for a batch quality check.</div>',
    unsafe_allow_html=True,
)

uploaded_files = st.file_uploader(
    "Choose image files",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    accept_multiple_files=True,
    help="Supported formats: JPG, JPEG, PNG, WEBP, BMP.",
    label_visibility="collapsed",
)

if not uploaded_files:
    st.markdown(
        "<div class='upload-note'>📷 <b>Ready for inspection.</b> Drag and drop produce images here, or use the browse button above. "
        "Your results will include the predicted produce class, spoilage probability, and visual explanation.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

file_names = [f.name for f in uploaded_files]
if len(uploaded_files) > 1:
    selected_index = st.selectbox(
        "Image to inspect in detail",
        options=list(range(len(uploaded_files))),
        format_func=lambda idx: file_names[idx],
    )
else:
    selected_index = 0
    st.caption(f"Selected file: **{file_names[0]}**")

weights_file = resolve_checkpoint(weights_path)
if not weights_file.exists():
    st.error(
        f"Model checkpoint not found: `{weights_file}`. Add the `.pth` file to the project or update the checkpoint path in the sidebar."
    )
    st.stop()

try:
    model, target_layer, device = get_cached_model(
        str(weights_file), arch, weights_file.stat().st_mtime_ns
    )
except Exception as exc:
    st.error(f"Could not load `{weights_file.name}` with `{arch}`: {exc}")
    st.stop()


# -----------------------------------------------------------------------------
# Inference (cache results within the session to avoid repeating work)
# -----------------------------------------------------------------------------
inspection_cache = st.session_state.setdefault("_freshharvest_inspection_cache", {})
analysis_results: list[dict | None] = []
analysis_errors: list[str | None] = []

progress = st.progress(0, text="Preparing image inspection…")
for index, uploaded in enumerate(uploaded_files):
    image_bytes = uploaded.getvalue()
    content_hash = hashlib.sha256(image_bytes).hexdigest()
    cache_key = (
        content_hash,
        str(weights_file),
        weights_file.stat().st_mtime_ns,
        arch,
        float(spoilage_threshold),
        float(overlay_alpha),
    )

    if cache_key not in inspection_cache:
        try:
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            started = time.perf_counter()
            result = analyze_produce_image(
                pil_image=pil_image,
                model=model,
                target_layer=target_layer,
                device=device,
                spoilage_threshold=spoilage_threshold,
                overlay_alpha=overlay_alpha,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            inspection_cache[cache_key] = {
                "result": result,
                "elapsed_ms": elapsed_ms,
            }
        except Exception as exc:
            inspection_cache[cache_key] = {"error": str(exc)}

    cached = inspection_cache[cache_key]
    if "error" in cached:
        analysis_results.append(None)
        analysis_errors.append(cached["error"])
    else:
        analysis_results.append(cached)
        analysis_errors.append(None)

    progress.progress(
        (index + 1) / len(uploaded_files),
        text=f"Inspecting {index + 1} of {len(uploaded_files)} image(s)…",
    )
progress.empty()

# Bound session memory when the user processes many different uploads.
while len(inspection_cache) > 24:
    inspection_cache.pop(next(iter(inspection_cache)))

active_result = analysis_results[selected_index]
if active_result is None:
    st.error(f"Inspection failed for `{file_names[selected_index]}`: {analysis_errors[selected_index]}")
    st.stop()

result = active_result["result"]
elapsed_ms = active_result["elapsed_ms"]


# -----------------------------------------------------------------------------
# Decision and summary metrics
# -----------------------------------------------------------------------------
is_spoiled = str(result.get("decision", "")).upper() == "SPOILED"
decision_class = "spoiled" if is_spoiled else "fresh"
decision_icon = "!" if is_spoiled else "✓"
decision_title = "REJECT / DIVERT · Spoilage detected" if is_spoiled else "PASS TO PACKING · Freshness check passed"
p_spoiled = float(result["p_spoiled"])
predicted_class = html.escape(str(result["predicted_class"]))
detected_fruit = html.escape(str(result["detected_fruit"]))

if is_spoiled:
    decision_copy = (
        f"Spoilage probability is <b>{p_spoiled:.1%}</b>, at or above the "
        f"configured threshold of <b>{spoilage_threshold:.0%}</b>. "
        f"Predicted class: <b>{predicted_class}</b>."
    )
else:
    decision_copy = (
        f"Spoilage probability is <b>{p_spoiled:.1%}</b>, below the "
        f"configured threshold of <b>{spoilage_threshold:.0%}</b>. "
        f"Predicted class: <b>{predicted_class}</b>."
    )

st.markdown(
    f"""
    <div class="decision-card {decision_class}">
        <div class="decision-icon">{decision_icon}</div>
        <div>
            <div class="decision-title">{decision_title}</div>
            <div class="decision-copy">{decision_copy}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Detected produce", result["detected_fruit"])
k2.metric("Top predicted class", result["predicted_class"])
k3.metric("Spoilage probability", f"{p_spoiled:.1%}")
k4.metric("Inference + Grad-CAM", f"{elapsed_ms:.1f} ms")


# -----------------------------------------------------------------------------
# Detailed results tabs
# -----------------------------------------------------------------------------
visual_tab, confidence_tab, batch_tab = st.tabs(
    ["🖼️  Visual inspection", "📊  Model confidence", "📦  Batch overview"]
)

with visual_tab:
    st.markdown(
        '<div class="section-heading"><span class="section-icon">⌕</span> Visual explanation</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Compare the model input with the Grad-CAM overlay and activation heatmap.</div>',
        unsafe_allow_html=True,
    )

    v1, v2, v3 = st.columns(3, gap="large")
    with v1:
        st.markdown('<div class="visual-panel"><div class="visual-label">01 · Input image</div>', unsafe_allow_html=True)
        st.image(result["resized_rgb"], use_container_width=True)
        st.markdown('<div class="visual-caption">Model input · 224 × 224 RGB</div></div>', unsafe_allow_html=True)
    with v2:
        st.markdown('<div class="visual-panel"><div class="visual-label">02 · Grad-CAM overlay</div>', unsafe_allow_html=True)
        st.image(result["overlay_rgb"], use_container_width=True)
        explained_class = html.escape(str(result.get("explained_class", result["predicted_class"])))
        st.markdown(f'<div class="visual-caption">Highlighted regions · {explained_class}</div></div>', unsafe_allow_html=True)
    with v3:
        st.markdown('<div class="visual-panel"><div class="visual-label">03 · Activation heatmap</div>', unsafe_allow_html=True)
        st.image(result["heatmap_rgb"], use_container_width=True)
        st.markdown('<div class="visual-caption">Spatial model activation · Jet color map</div></div>', unsafe_allow_html=True)

    st.markdown(" ")
    left_info, right_info = st.columns(2)
    with left_info:
        st.markdown(
            '<div class="info-card"><div class="info-card-title">How to read Grad-CAM</div>'
            '<div class="info-card-copy">The overlay highlights image regions that contributed most to the selected class prediction. '
            'It is an explanation of model attention, not a pixel-level defect segmentation mask.</div></div>',
            unsafe_allow_html=True,
        )
    with right_info:
        st.markdown(
            '<div class="info-card"><div class="info-card-title">Inspection rule</div>'
            f'<div class="info-card-copy">The current decision threshold is <b>{spoilage_threshold:.0%}</b>. '
            'Adjust it in the sidebar to change the fresh/spoiled routing decision.</div></div>',
            unsafe_allow_html=True,
        )

with confidence_tab:
    confidence_left, confidence_right = st.columns([1.1, 0.9], gap="large")
    with confidence_left:
        st.markdown(
            '<div class="section-heading"><span class="section-icon">≋</span> Top-5 class predictions</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="section-subtitle">Highest-scoring classes from the 16-class classifier.</div>',
            unsafe_allow_html=True,
        )
        df_top5 = pd.DataFrame(result["top5"]).copy()
        if "probability" in df_top5.columns:
            df_top5["probability"] = df_top5["probability"].map(lambda value: f"{float(value):.2%}")
        st.dataframe(df_top5, use_container_width=True, hide_index=True)

    with confidence_right:
        st.markdown(
            '<div class="section-heading"><span class="section-icon">◒</span> Freshness risk</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="section-subtitle">Binary probability split used for the routing decision.</div>',
            unsafe_allow_html=True,
        )
        df_binary = pd.DataFrame(
            {
                "State": ["Fresh", "Spoiled"],
                "Probability": [float(result["p_fresh"]), float(result["p_spoiled"])],
            }
        ).set_index("State")
        st.bar_chart(df_binary, y="Probability", height=250)
        st.progress(min(max(p_spoiled, 0.0), 1.0), text=f"Spoilage risk · {p_spoiled:.1%}")

with batch_tab:
    st.markdown(
        '<div class="section-heading"><span class="section-icon">▦</span> Batch inspection summary</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Inspection status and spoilage scores for every uploaded image in this session.</div>',
        unsafe_allow_html=True,
    )

    batch_rows = []
    for filename, item, error in zip(file_names, analysis_results, analysis_errors):
        if item is None:
            batch_rows.append(
                {
                    "Filename": filename,
                    "Produce": "—",
                    "Predicted class": "—",
                    "Spoilage probability": None,
                    "Decision": "ERROR",
                }
            )
        else:
            item_result = item["result"]
            batch_rows.append(
                {
                    "Filename": filename,
                    "Produce": item_result["detected_fruit"],
                    "Predicted class": item_result["predicted_class"],
                    "Spoilage probability": float(item_result["p_spoiled"]),
                    "Decision": item_result["decision"],
                }
            )

    batch_df = pd.DataFrame(batch_rows)
    passed_count = int((batch_df["Decision"].astype(str).str.upper() == "FRESH").sum()) if not batch_df.empty else 0
    rejected_count = int((batch_df["Decision"].astype(str).str.upper() == "SPOILED").sum()) if not batch_df.empty else 0
    failed_count = int((batch_df["Decision"].astype(str).str.upper() == "ERROR").sum()) if not batch_df.empty else 0

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Images uploaded", len(uploaded_files))
    b2.metric("Fresh / pass", passed_count)
    b3.metric("Spoiled / divert", rejected_count)
    b4.metric("Inspection errors", failed_count)

    st.dataframe(
        batch_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Filename": st.column_config.TextColumn("Filename", width="large"),
            "Spoilage probability": st.column_config.ProgressColumn(
                "Spoilage probability",
                min_value=0.0,
                max_value=1.0,
                format="percent",
            ),
            "Decision": st.column_config.TextColumn("Decision", width="small"),
        },
    )

    if failed_count:
        with st.expander("View files that could not be inspected"):
            for filename, error in zip(file_names, analysis_errors):
                if error:
                    st.write(f"**{filename}** — {error}")


st.markdown(
    "<div style='text-align:center;color:#8a9992;font-size:0.72rem;padding-top:1.8rem;'>"
    "FRESHHARVEST AI · COMPUTER VISION QUALITY INSPECTION</div>",
    unsafe_allow_html=True,
)
