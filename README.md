# People Detection & Frame-Edge Entry/Exit Counting

A Streamlit app that detects and tracks people in uploaded videos, then estimates how many people enter or leave through the video frame edges.

[Open the hosted app](https://countflow.streamlit.app/)

## What it does

- Detects people with Ultralytics YOLO and tracks them with ByteTrack.
- Counts **IN** when a new tracked person is first detected in the configurable edge zone.
- Counts **OUT** when a tracked person was last detected in the edge zone and then disappears for a short grace period.
- Shows processing progress, totals, crossing events, and an annotated output video.
- Provides downloads for the annotated video and event log as CSV.

## Important counting behavior

This app counts entry and exit at the boundaries of the camera frame. It does not count people who enter or leave an area inside the frame, and it does not use a virtual line. Set the edge zone wide enough to include detections near the image boundary.

Counts are estimates. Occlusion, missed detections, and ByteTrack ID changes can cause missed or duplicate events. Review the event log and annotated video when evaluating results.

## Video limits

- MP4 upload, up to 25 MB
- Up to 15 seconds
- Maximum resolution: 1280 × 720

The `.mp4` extension alone does not guarantee a valid video; the app checks that OpenCV can open it and read valid video properties.

## Project layout

```text
.
├── app/
│   └── app.py
├── src/
│   ├── counter.py
│   ├── video_validator.py
│   └── bytetrack.yaml
├── models/
│   └── yolov8n.pt
├── notebook/
│   └── Jupyter notebooks
├── requirements.txt
├── runtime.txt
└── .gitignore
```

## Run locally

Requires Python 3.13 and pip.

```bash
git clone https://github.com/HimashMadushanka/YOLO-Bidirectional-People-Counting.git
cd YOLO-Bidirectional-People-Counting
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install packages and start the app:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

The YOLO weights are expected at `models/yolov8n.pt`. The model file must be included in the deployed repository.

## Deployment

Deploy the repository with Streamlit Community Cloud using `app/app.py` as the app entry point. Keep `requirements.txt`, `runtime.txt`, and `models/yolov8n.pt` in the repository so the runtime, packages, and model are available after deployment.

## Author

**K. Himash Madushanka**  
BSc (Hons) Data Science Undergraduate, Sabaragamuwa University of Sri Lanka  
[GitHub](https://github.com/HimashMadushanka) · [Live app](https://countflow.streamlit.app/)
