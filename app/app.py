import sys
import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.counter import DoorZoneCounter
from src.video_validator import validate_video

st.set_page_config(page_title="People Counting System", page_icon="ðŸš¶", layout="wide")
st.markdown("""
<style>
.main-title {font-size: 32px; font-weight: 700; color: #2563EB;}
.subtitle {font-size: 15px; color: #64748b;}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="main-title">People Counting System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Based People Detection, Tracking & Bidirectional Counting</div>', unsafe_allow_html=True)
st.divider()

MODEL_PATH = PROJECT_DIR / "models" / "yolov8n.pt"
if not MODEL_PATH.is_file():
    MODEL_PATH = PROJECT_DIR / "notebook" / "yolov8n.pt"

uploaded_file = st.file_uploader("Upload an MP4 video (maximum 25 MB)", type=["mp4"])
if uploaded_file is None:
    st.info("Upload an MP4 video to configure and start counting.")
    st.stop()

video_bytes = uploaded_file.getvalue()
with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_input:
    temp_input.write(video_bytes)
    input_path = Path(temp_input.name)

valid, video_info = validate_video(input_path)
if not valid:
    st.error(video_info)
    input_path.unlink(missing_ok=True)
    st.stop()

width = video_info["width"]
height = video_info["height"]
fps = video_info["fps"]
frame_count = video_info["frames"]
duration = video_info["duration"]
st.success("Video validation successful!")
info_cols = st.columns(3)
info_cols[0].metric("Resolution", f"{width} Ã— {height}")
info_cols[1].metric("Duration", f"{duration:.2f} sec")
info_cols[2].metric("File size", f"{video_info['size_mb']:.2f} MB")

st.subheader("Door Zones")
st.caption("Draw rectangular zones across the doorway paths. Set the axis and interior side for each door. The counter uses tracked crossings through the zone, not a virtual line.")
zone_columns = st.columns(2)
with zone_columns[0]:
    st.markdown("**Door 1 ? central exit**")
    d1_x1 = st.slider("Door 1 left", 0, width - 2, int(width * 0.43), key="d1x1")
    d1_x2 = st.slider("Door 1 right", d1_x1 + 1, width, int(width * 0.68), key="d1x2")
    d1_y1 = st.slider("Door 1 top", 0, height - 2, int(height * 0.32), key="d1y1")
    d1_y2 = st.slider("Door 1 bottom", d1_y1 + 1, height, max(d1_y1 + 1, int(height * 0.60)), key="d1y2")
    d1_axis_label = st.selectbox("Door 1 movement axis", ["Up / down", "Left / right"], key="d1axis")
    d1_inside_label = st.selectbox("Door 1 interior side", ["Bottom", "Top"] if d1_axis_label == "Up / down" else ["Left", "Right"], key="d1inside")
with zone_columns[1]:
    st.markdown("**Door 2 ? right exit**")
    d2_x1 = st.slider("Door 2 left", 0, width - 2, int(width * 0.80), key="d2x1")
    d2_x2 = st.slider("Door 2 right", d2_x1 + 1, width, int(width * 0.94), key="d2x2")
    d2_y1 = st.slider("Door 2 top", 0, height - 2, int(height * 0.25), key="d2y1")
    d2_y2 = st.slider("Door 2 bottom", d2_y1 + 1, height, max(d2_y1 + 1, int(height * 0.60)), key="d2y2")
    d2_axis_label = st.selectbox("Door 2 movement axis", ["Up / down", "Left / right"], index=1, key="d2axis")
    d2_inside_label = st.selectbox("Door 2 interior side", ["Bottom", "Top"] if d2_axis_label == "Up / down" else ["Left", "Right"], key="d2inside")

zones = [
    {"x_min": d1_x1, "x_max": d1_x2, "y_min": d1_y1, "y_max": d1_y2,
     "axis": "vertical" if d1_axis_label == "Up / down" else "horizontal",
     "interior_side": d1_inside_label.lower()},
    {"x_min": d2_x1, "x_max": d2_x2, "y_min": d2_y1, "y_max": d2_y2,
     "axis": "vertical" if d2_axis_label == "Up / down" else "horizontal",
     "interior_side": d2_inside_label.lower()},
]
preview_cap = cv2.VideoCapture(str(input_path))
preview_ok, preview_frame = preview_cap.read()
preview_cap.release()
if preview_ok:
    for i, zone in enumerate(zones):
        cv2.rectangle(preview_frame, (zone["x_min"], zone["y_min"]), (zone["x_max"], zone["y_max"]), (255, 180, 0), 3)
        cv2.putText(preview_frame, f"DOOR {i + 1}", (zone["x_min"] + 8, max(28, zone["y_min"] + 28)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 180, 0), 2)
    st.image(preview_frame, channels="BGR", caption="Check both rectangles against the doorways before processing.")
confirmation_frames = st.slider("Consecutive detections to confirm a crossing", 2, 8, 3)

if st.button("Start Processing", type="primary"):
    output_path = None
    cap = None
    writer = None
    try:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {MODEL_PATH}")

        counter = DoorZoneCounter(zones, confirmation_frames)
        model = YOLO(str(MODEL_PATH))  # fresh model/tracker session per processing run
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError("Unable to reopen the validated video for processing.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_output:
            output_path = Path(temp_output.name)
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Could not create the annotated output video.")

        progress = st.progress(0)
        status_text = st.empty()
        status_text.info("Preparing video processing...")
        start_time = time.time()
        processed_frames = 0

        while True:
            success, frame = cap.read()
            if not success:
                break
            processed_frames += 1
            results = model.track(
                frame,
                persist=True,
                tracker=str(PROJECT_DIR / "src" / "bytetrack.yaml"),
                classes=[0],
                conf=0.2,
                imgsz=960,
                verbose=False,
            )
            result = results[0]
            active_ids = []
            boxes_obj = result.boxes
            if boxes_obj is not None and boxes_obj.id is not None:
                boxes = boxes_obj.xyxy.cpu().numpy()
                active_ids = boxes_obj.id.int().cpu().tolist()
                for box, track_id in zip(boxes, active_ids):
                    x1, y1, x2, y2 = map(int, box)
                    counter.update(track_id, (x1, y1, x2, y2), processed_frames)
                    status = counter.status(track_id)
                    color = {"IN": (0, 200, 0), "OUT": (0, 0, 255), "UNKNOWN": (0, 215, 255)}[status]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"ID: {track_id} {status}", (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            for zone in zones:
                cv2.rectangle(frame, (zone["x_min"], zone["y_min"]), (zone["x_max"], zone["y_max"]), (255, 180, 0), 2)
            cv2.putText(frame, f"IN: {counter.in_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"OUT: {counter.out_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            writer.write(frame)
            progress.progress(min(processed_frames / frame_count, 1.0))
            status_text.info(f"Processing: {processed_frames}/{frame_count} frames")

        if processed_frames == 0:
            raise RuntimeError("No video frames were processed.")

        # Finalize the MP4 container before Streamlit reads or serves it.
        # The moov/index atom is often written only when VideoWriter is closed.
        cap.release()
        cap = None
        writer.release()
        writer = None
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("The output video is empty or could not be finalized.")

        progress.progress(1.0)
        status_text.success("Video processing completed successfully!")
        processing_time = time.time() - start_time

        st.subheader("Counting Results")
        result_cols = st.columns(3)
        result_cols[0].metric("TOTAL IN", counter.in_count, delta="Entry crossings")
        result_cols[1].metric("TOTAL OUT", counter.out_count, delta="Exit crossings")
        result_cols[2].metric("TOTAL CROSSINGS", counter.in_count + counter.out_count)
        st.caption(f"Processing time: {processing_time:.2f} sec")

        st.subheader("Crossing Event History")
        if counter.events:
            event_df = pd.DataFrame(counter.events)
            st.dataframe(event_df, use_container_width=True, hide_index=True)
            st.download_button("Download events CSV", event_df.to_csv(index=False), "crossing_events.csv", "text/csv")
        else:
            st.info("No confirmed crossing events found.")

        st.subheader("Annotated Video")
        st.video(str(output_path))
        st.download_button("Download annotated video", output_path.read_bytes(), "people_counting_result.mp4", "video/mp4")

    except FileNotFoundError as error:
        st.error(f"Required file missing: {error}")
    except RuntimeError as error:
        st.error(f"Processing error: {error}")
    except Exception as error:
        st.error(f"Unexpected error: {error}")
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        input_path.unlink(missing_ok=True)
        if output_path is not None:
            output_path.unlink(missing_ok=True)
