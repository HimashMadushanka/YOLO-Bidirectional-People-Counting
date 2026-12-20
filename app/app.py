
import streamlit as st
import cv2
import tempfile
import time
import pandas as pd
import sys

from pathlib import Path
from ultralytics import YOLO

# Streamlit may set app/ as the import root; add the project root so src is
# importable regardless of the directory used to launch the app.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.counter import PeopleCounter


st.set_page_config(
    page_title="AI People Counting",
    page_icon="👥",
    layout="wide"
)

st.title("AI People Detection & Counting")
st.write("YOLO + ByteTrack + Improved Counting")


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


model = load_model()

uploaded_file = st.file_uploader(
    "Upload MP4 Video",
    type=["mp4"]
)

if uploaded_file:

    st.subheader("Counting Configuration")

    line_y = st.slider(
        "Counting Line Y",
        min_value=0,
        max_value=720,
        value=300
    )

    direction = st.selectbox(
        "IN Direction",
        ["TOP_TO_BOTTOM", "BOTTOM_TO_TOP"]
    )

    hysteresis = st.slider(
        "Line Safety Distance",
        5, 60, 25
    )

    confirmation_frames = st.slider(
        "Confirmation Frames",
        2, 8, 3
    )

    if st.button("Start Processing"):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp:

            temp.write(uploaded_file.getvalue())
            input_path = temp.name

        cap = cv2.VideoCapture(input_path)

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if (
            not cap.isOpened()
            or fps <= 0
            or width <= 0
            or height <= 0
        ):
            st.error("Invalid video file.")
            cap.release()
            Path(input_path).unlink(missing_ok=True)
            st.stop()

        if line_y >= height:
            st.error("Counting line is outside the video.")
            cap.release()
            Path(input_path).unlink(missing_ok=True)
            st.stop()

        counter = PeopleCounter(
            line_y=line_y,
            hysteresis=hysteresis,
            confirmation_frames=confirmation_frames,
            entry_direction=direction
        )

        output_folder = Path("outputs/processed_videos")
        output_folder.mkdir(parents=True, exist_ok=True)

        output_path = output_folder / "web_result.mp4"

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        progress = st.progress(0)
        status = st.empty()

        frame_number = 0
        start_time = time.time()

        try:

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
                    ids = result.boxes.id.int().cpu().tolist()

                    for box, track_id in zip(boxes, ids):

                        x1, y1, x2, y2 = box

                        center_y = (y1 + y2) / 2

                        counter.update(
                            track_id,
                            center_y,
                            frame_number
                        )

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
                    f"IN: {counter.in_count}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated,
                    f"OUT: {counter.out_count}",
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
                    f"Processing {frame_number}/{total_frames}"
                )

        finally:

            cap.release()
            writer.release()
            Path(input_path).unlink(missing_ok=True)

        processing_time = time.time() - start_time

        if frame_number == 0:
            st.error("No video frames were processed.")
            st.stop()

        st.success("Processing completed!")

        col1, col2, col3 = st.columns(3)

        col1.metric("IN", counter.in_count)
        col2.metric("OUT", counter.out_count)
        col3.metric("Time", f"{processing_time:.2f}s")

        st.subheader("Processed Video")
        st.video(str(output_path))

        events_df = pd.DataFrame(counter.events)

        st.subheader("Crossing Event Log")
        st.dataframe(events_df)

        st.download_button(
            "Download Events CSV",
            events_df.to_csv(index=False),
            file_name="crossing_events.csv",
            mime="text/csv"
        )

        st.download_button(
            "Download Processed Video",
            output_path.read_bytes(),
            file_name="people_counting_result.mp4",
            mime="video/mp4"
        )

else:

    st.info("Upload an MP4 video to begin.")
