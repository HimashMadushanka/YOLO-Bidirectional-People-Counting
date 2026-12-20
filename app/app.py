
import streamlit as st
import cv2
import tempfile
import time
import pandas as pd

from pathlib import Path
from ultralytics import YOLO


# -----------------------------
# 1. PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="AI People Counting",
    page_icon="👥",
    layout="wide"
)

st.title("AI People Detection & Counting")
st.write("YOLO + ByteTrack Bidirectional People Counting System")


# -----------------------------
# 2. LOAD YOLO MODEL
# -----------------------------

@st.cache_resource
def load_model():
    # Keep the bundled weights as the first choice so startup does not depend
    # on GitHub being reachable (the project stores them under notebook/).
    weights = Path(__file__).resolve().parent.parent / "notebook" / "yolov8n.pt"
    if weights.is_file():
        return YOLO(str(weights))

    try:
        return YOLO("yolov8n.pt")
    except Exception as exc:
        raise RuntimeError(
            "YOLO weights were not found locally and could not be downloaded. "
            f"Place yolov8n.pt in {weights.parent} and restart the app."
        ) from exc


model = load_model()


# -----------------------------
# 3. VIDEO UPLOAD
# -----------------------------

uploaded_file = st.file_uploader(
    "Upload MP4 Video",
    type=["mp4"]
)


# -----------------------------
# 4. COUNTING LINE SETTINGS
# -----------------------------

if uploaded_file:

    st.subheader("Counting Configuration")

    line_y = st.slider(
        "Counting Line Y Coordinate",
        min_value=0,
        max_value=720,
        value=300
    )

    direction = st.selectbox(
        "Select IN Direction",
        ["Top to Bottom", "Bottom to Top"]
    )


    # -----------------------------
    # 5. PROCESS VIDEO
    # -----------------------------

    if st.button("Start Processing"):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            input_path = temp_file.name

        cap = cv2.VideoCapture(input_path)

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if not cap.isOpened() or fps <= 0 or width <= 0 or height <= 0:
            st.error("Invalid or unsupported video.")
            cap.release()
            Path(input_path).unlink(missing_ok=True)
            st.stop()

        if line_y >= height:
            st.error("Counting line must be inside the video frame.")
            cap.release()
            Path(input_path).unlink(missing_ok=True)
            st.stop()

        output_path = "outputs/processed_videos/web_output.mp4"

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        in_count = 0
        out_count = 0

        person_states = {}
        counted_events = set()

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        progress = st.progress(0)
        status = st.empty()

        start_time = time.time()
        frame_number = 0

        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=0.4,
                verbose=False
            )

            result = results[0]

            if result.boxes.id is not None:

                boxes = result.boxes.xyxy.cpu().numpy()

                track_ids = (
                    result.boxes.id.int().cpu().tolist()
                )

                for box, track_id in zip(boxes, track_ids):

                    x1, y1, x2, y2 = box

                    center_y = (y1 + y2) / 2

                    current_side = (
                        "ABOVE"
                        if center_y < line_y
                        else "BELOW"
                    )

                    if track_id not in person_states:

                        person_states[track_id] = current_side
                        continue

                    previous_side = person_states[track_id]

                    if previous_side != current_side:

                        event = (
                            track_id,
                            previous_side,
                            current_side
                        )

                        if event not in counted_events:

                            if direction == "Top to Bottom":

                                if previous_side == "ABOVE":
                                    in_count += 1
                                else:
                                    out_count += 1

                            else:

                                if previous_side == "BELOW":
                                    in_count += 1
                                else:
                                    out_count += 1

                            counted_events.add(event)

                        person_states[track_id] = current_side

            annotated = result.plot()

            cv2.line(
                annotated,
                (0, line_y),
                (width, line_y),
                (0, 255, 0),
                3
            )

            cv2.putText(
                annotated,
                f"IN: {in_count}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"OUT: {out_count}",
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

            writer.write(annotated)

            frame_number += 1

            progress.progress(
                min(frame_number / max(total_frames, 1), 1.0)
            )

            status.write(
                f"Processing frame {frame_number}/{total_frames}"
            )

        cap.release()
        writer.release()

        Path(input_path).unlink(missing_ok=True)

        processing_time = time.time() - start_time

        # -----------------------------
        # 6. DISPLAY RESULTS
        # -----------------------------

        st.success("Video processing completed!")

        col1, col2, col3 = st.columns(3)

        col1.metric("IN Count", in_count)
        col2.metric("OUT Count", out_count)
        col3.metric(
            "Processing Time",
            f"{processing_time:.2f} sec"
        )

        st.subheader("Processed Video")

        st.video(output_path)

        st.download_button(
            "Download Processed Video",
            data=Path(output_path).read_bytes(),
            file_name="people_counting_result.mp4",
            mime="video/mp4"
        )

        st.subheader("Counting Summary")

        summary = pd.DataFrame([{
            "IN": in_count,
            "OUT": out_count,
            "Total Crossings": in_count + out_count,
            "Processing Time (seconds)": round(
                processing_time, 2
            )
        }])

        st.dataframe(summary, use_container_width=True)

        st.download_button(
            "Download Counting CSV",
            data=summary.to_csv(index=False),
            file_name="counting_summary.csv",
            mime="text/csv"
        )

else:

    st.info("Please upload an MP4 video to start.")
