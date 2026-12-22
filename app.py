"""
Lab Assignment 2 - PPE Object Detection Web Application
Fine-tuned YOLO11n on the Ultralytics Construction-PPE dataset.

The application loads the FINE-TUNED weights (best.pt), not the original yolo11n.pt.
"""

import io
import time
from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO

# --------------------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------------------
st.set_page_config(page_title="Construction PPE Detection", page_icon="helmet", layout="wide")

WEIGHTS = Path(__file__).parent / "best.pt"

CLASS_INFO = {
    "helmet": ("compliant", "#1a9850"),
    "gloves": ("compliant", "#1a9850"),
    "vest": ("compliant", "#1a9850"),
    "boots": ("compliant", "#1a9850"),
    "goggles": ("compliant", "#1a9850"),
    "no_helmet": ("violation", "#d73027"),
    "no_gloves": ("violation", "#d73027"),
    "no_vest": ("violation", "#d73027"),
    "no_boots": ("violation", "#d73027"),
    "no_goggle": ("violation", "#d73027"),
    "Person": ("other", "#4575b4"),
    "forklift": ("other", "#4575b4"),
}


@st.cache_resource(show_spinner="Loading the fine-tuned model...")
def load_model():
    if not WEIGHTS.exists():
        return None
    return YOLO(str(WEIGHTS))


model = load_model()

# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Detection settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU (NMS) threshold", 0.1, 0.9, 0.45, 0.05)
    imgsz = st.select_slider("Inference image size", [320, 416, 512, 640, 768], value=640)

    st.divider()
    st.subheader("Model")
    if model is not None:
        st.success("Fine-tuned best.pt loaded")
        st.caption(f"Classes: {len(model.names)}")
        st.caption(f"Size: {WEIGHTS.stat().st_size / 1e6:.1f} MB")
    else:
        st.error("best.pt not found")

    st.divider()
    st.caption(
        "Base checkpoint: YOLO11n (COCO) - fine-tuned on the Ultralytics "
        "Construction-PPE dataset (CC BY 4.0)."
    )

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
st.title("Construction Site PPE Detection")
st.markdown(
    "Upload a photograph of a construction site. The fine-tuned YOLO11n model locates people and "
    "personal protective equipment, and flags missing equipment as a safety violation."
)

if model is None:
    st.error(
        "**best.pt is missing.** Upload the fine-tuned weights produced by the training notebook "
        "into the same folder as `app.py`."
    )
    st.stop()

uploaded = st.file_uploader(
    "Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"], accept_multiple_files=False
)

if uploaded is None:
    st.info("Waiting for an image. Supported formats: JPG, PNG, BMP, WEBP.")
    st.stop()

image = Image.open(uploaded).convert("RGB")

# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------
start = time.perf_counter()
# Pass the PIL image itself: Ultralytics expects BGR for numpy arrays and converts PIL for us
results = model.predict(image, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
elapsed_ms = (time.perf_counter() - start) * 1000

annotated = Image.fromarray(results.plot()[:, :, ::-1])  # BGR -> RGB

boxes = results.boxes
detections = []
if boxes is not None and len(boxes):
    for cls_id, score, xyxy in zip(boxes.cls, boxes.conf, boxes.xyxy):
        name = model.names[int(cls_id)]
        kind, _ = CLASS_INFO.get(name, ("other", "#777777"))
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        detections.append(
            {
                "Object": name,
                "Category": kind,
                "Confidence": round(float(score), 3),
                "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
            }
        )

# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------
left, right = st.columns(2)
with left:
    st.subheader("Original image")
    st.image(image, use_container_width=True)
with right:
    st.subheader("Detected objects")
    st.image(annotated, use_container_width=True)

st.divider()

total = len(detections)
violations = sum(1 for d in detections if d["Category"] == "violation")
compliant = sum(1 for d in detections if d["Category"] == "compliant")
people = sum(1 for d in detections if d["Object"] == "Person")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Objects detected", total)
c2.metric("PPE present", compliant)
c3.metric("PPE violations", violations)
c4.metric("Inference time", f"{elapsed_ms:.0f} ms")

if total == 0:
    st.warning(
        "No objects above the confidence threshold. Try lowering it in the sidebar, or use an "
        "image that shows a construction scene more clearly."
    )
else:
    if violations:
        st.error(f"{violations} missing-PPE detection(s) in this image.")
    else:
        st.success("No missing-PPE detections above the current threshold.")

    st.subheader("Detection details")
    st.dataframe(
        sorted(detections, key=lambda d: -d["Confidence"]),
        use_container_width=True,
        hide_index=True,
    )

    counts = {}
    for d in detections:
        counts[d["Object"]] = counts.get(d["Object"], 0) + 1
    st.subheader("Objects per class")
    st.bar_chart(counts)

# --------------------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------------------
buf = io.BytesIO()
annotated.save(buf, format="PNG")
st.download_button(
    "Download the annotated image",
    data=buf.getvalue(),
    file_name=f"detected_{Path(uploaded.name).stem}.png",
    mime="image/png",
)

st.caption(
    f"People detected: {people} | threshold conf={conf}, IoU={iou}, imgsz={imgsz} | "
    "Model: fine-tuned YOLO11n (best.pt)"
)
