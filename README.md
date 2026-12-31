# FreshHarvest AI — Automated Produce Freshness Inspection

A real-time computer vision pipeline built in **PyTorch** to classify fruit freshness across 8 produce categories (`Banana`, `Lemon`, `Lulo`, `Mango`, `Orange`, `Strawberry`, `Tamarillo`, `Tomato`) into 16 fine-grained classes (`F_*` Fresh vs. `S_*` Spoiled) and map predictions to binary `Fresh` vs. `Spoiled` conveyor sorting decisions.

---

Live Link: https://freshharvest-ai-vis.streamlit.app

---

![Homepage](imgs/home.png)

## 1. Key Results Summary

### Model Comparison (16-Class Classification)
| Model | Best Val Acc | Test Acc (16-Class) | Binary Test Acc | Single-Image Latency | Batch-64 Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Custom CNN** | `67.33%` | — | — | `1.32 ms` | — |
| **MobileNetV3-Large** | `90.00%` | — | — | `12.06 ms` | — |
| **EfficientNet-B0** | `93.04%` | — | — | `17.22 ms` <br>(`38.26 ms` bench) | `130.8 FPS` <br>(`7.65 ms/img`) |
| **EfficientNetV2-S (Winner)** | **`97.08%`** | **`97.71%`** | **`99.12%`** | `51.23 ms` <br>(`78.11 ms` bench) | `28.1 FPS` <br>(`35.64 ms/img`) |

### High-Risk Error Audit (`EfficientNetV2-S` on Test Set)
Evaluated across 2,400 test images (150 per class) with specific focus on high-complaint produce (**Strawberry**, **Tomato**, and **Mango**):
* **False Fresh Rate (`P(Spoiled) > 0.50` & `> 0.35`):** **`0.00%`** (`0 / 150` spoiled samples misclassified as fresh) across all three focus fruits.
* **Primary 16-Class Confusion:** `S_Lemon` recall (`84.67%`), with occasional spoiled lemons misclassified as `F_Lemon`.

---

## 2. Dataset & Leakage-Free Pipeline
* **Dataset Scale:** 16,000 total `224x224` RGB images (`1,000` images per class across 16 folders, zero corrupt files).
* **Sequential Split Strategy:** Each folder is sorted by filename and split into contiguous blocks (`70%` Train / `15%` Val / `15%` Test) rather than randomly sampled, preventing consecutive burst/video frames of the same physical fruit from leaking across splits.
* **Domain-Safe Augmentations:** Random horizontal/vertical flips, `±30°` rotations, and mild brightness/contrast jitter (`0.2`). **Hue shifts are disabled (`0.0`)** so fresh yellow/green produce is not artificially shifted toward spoiled brown tones.

---

## 3. Repository Structure

```text
Fresh_Harvest/
├── notebooks/
│   └── FreshHarvest_AI.ipynb               # End-to-end EDA, training, evaluation, Grad-CAM & ONNX export
├── src/
│   └── fresh_harvest/
│       └── __init__.py                     # Package initialization
├── imgs/
│   └── home.png                            # Streamlit app demo screenshot
├── app/
│   ├── app.py                              # Interactive Streamlit UI with Grad-CAM heatmaps
│   ├── inference.py                        # Model loader, spoilage threshold logic & Grad-CAM engine
│   ├── efficientnet_b0_best.pth            # Trained EfficientNet-B0 checkpoint
│   ├── efficientnet_v2_s.pth               # Trained EfficientNetV2-S checkpoint
│   └── mobilenet_v3_large_best.pth         # Trained MobileNetV3-Large checkpoint
├── pyproject.toml                          # Project dependencies managed by uv
└── README.md                               # Project documentation
```

---

## 4. Setup & Usage

### Environment Setup
Sync dependencies from `pyproject.toml` using `uv`:
```bash
uv sync
```

### Model Training & Evaluation (Jupyter Notebook)
All model development, evaluation, and benchmarking are self-contained inside `notebooks/FreshHarvest_AI.ipynb`:
1. **EDA & Splitting:** Point `DATA_DIR` to the 16-folder dataset root to verify folder counts, image integrity, consecutive frame similarity, and deterministic `70/15/15` sequential block splits.
2. **Model Training:** Trains the 4-block baseline CNN from scratch and fine-tunes `MobileNetV3-Large`, `EfficientNet-B0`, and `EfficientNetV2-S` (6 epochs frozen head warmup + 10 epochs top-3 block fine-tuning with cosine annealing), exporting `.pth` checkpoints into `app/`.
3. **Evaluation & Explainability:** Generates the `16x16` classification report, evaluates binary `P(Spoiled)` thresholds (`0.50` vs. `0.35`) on high-complaint produce, and visualizes Grad-CAM heatmaps.
4. **Benchmarking & ONNX Export:** Measures single-image and batched throughput (`batch_size = 1, 8, 32, 64`) and exports ONNX artifacts.

### Running the Streamlit Inspection App
Launch the interactive web application from the `app/` directory (or pass the path from the project root):
```bash
cd app
uv run streamlit run app.py
```
**App Capabilities:**
* **Backbone & Checkpoint Switching:** Select between `efficientnet_v2_s` (`efficientnet_v2_s.pth`), `efficientnet_b0` (`efficientnet_b0_best.pth`), and `mobilenet_v3_large` (`mobilenet_v3_large_best.pth`) in the sidebar.
* **Risk-Calibrated Thresholding:** Adjust the `P(Spoiled)` rejection threshold (`0.35` default) in real time to balance False Fresh escapes against false alarms.
* **Grad-CAM Explainability:** Side-by-side inspection of the `224x224` RGB input, blended Grad-CAM overlay, and raw spatial activation heatmap to verify focus on rot, bruising, or mold.
* **Single & Batch Triage:** Upload individual produce images or batch-inspect multiple images with pass/reject summaries.

---

## 5. Production Conveyor Architecture (Crate-to-Fruit)
To bridge single-fruit `224x224` training data with multi-fruit warehouse crates:
1. **Hardware Layer:** Overhead global-shutter camera + uniform diffused LED dome lighting synced to conveyor belt speed to eliminate motion blur and warehouse glare/shadow drift.
2. **Stage 1 — Multi-Fruit Detector:** Lightweight YOLO object detector localizes individual fruits inside passing crates and extracts padded `224x224` crops.
3. **Stage 2 — Freshness Classifier:** Exported ONNX classifier scores each crop in real time; any crop exceeding `P(Spoiled) > 0.35` triggers an automated sorting reject or operator alert.