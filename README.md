# People Detection & Frame-Edge Counting

A video analytics application that detects and tracks people, then estimates entries and exits at the boundaries of the camera frame.

<p align="center">
  <a href="https://countflow.streamlit.app/">Launch the live application</a>
  &nbsp; | &nbsp;
  <a href="https://github.com/HimashMadushanka/YOLO-Bidirectional-People-Counting">View source on GitHub</a>
</p>

## Overview

Upload a short MP4 video and the application uses **YOLOv8n** to detect people and **ByteTrack** to maintain track IDs. It displays processing progress, entry and exit totals, an event log, and an annotated video that can be downloaded.

## Features

- Person detection and tracking with Ultralytics YOLO and ByteTrack
- Configurable frame-edge zone for entry and exit estimates
- Annotated detections: **green** for IN, **red** for OUT, **yellow** when direction is undetermined
- IN/OUT totals and downloadable CSV event history
- Annotated video preview and MP4 download
- Fresh counter and tracker state for each processing run

## Counting method

This version uses the **video frame edges** as the entry and exit boundary; it does not use a counting line. A newly detected track inside the edge zone is counted as **IN**. A track last seen in that zone and then missing for a grace period is counted as **OUT**.

These totals estimate movement into and out of the camera view. They do not automatically represent entry into or exit from a real-world building unless the camera is positioned so the frame boundary matches that doorway. People already in view when a clip starts are not necessarily counted as new entries. Occlusion, missed detections, and tracker ID changes can cause missed or duplicate events. Review the annotated video and event CSV against manually checked counts when evaluating accuracy.

## Video requirements

| Requirement | Limit |
|---|---:|
| File type | MP4 upload |
| File size | 25 MB maximum |
| Duration | 15 seconds maximum |
| Resolution | 1280 × 720 maximum |

The file extension alone does not establish that a video is valid. The app checks that OpenCV can open the file and read valid video properties.


## Installation and local use

**Requirements:** Python 3.13 and pip.

```bash
git clone https://github.com/HimashMadushanka/YOLO-Bidirectional-People-Counting.git
cd YOLO-Bidirectional-People-Counting
python -m venv .venv
```

Activate the environment and install the packages:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app/app.py
```

The model file must be available at `models/yolov8n.pt`. Keep it in the deployed repository so the app does not depend on downloading weights at startup.

## Deployment

For Streamlit Community Cloud, connect the GitHub repository and choose `app/app.py` as the app entry point. Commit and push the current source, `requirements.txt`, `runtime.txt`, and `models/yolov8n.pt` before deployment or rebooting the app.


## Technologies

Python · Streamlit · Ultralytics YOLO · ByteTrack · OpenCV · NumPy · pandas · Jupyter Notebook

## AI tools and external resources

ChatGPT was used for coding guidance, debugging, and documentation drafting. The application uses pretrained YOLOv8n weights and the ByteTrack tracking method; no custom model training is claimed. Review and attribute external packages, pretrained weights, and any reused code according to their licenses and applicable course requirements.

## Author

**K. Himash Madushanka**  
BSc (Hons) Data Science Undergraduate, Sabaragamuwa University of Sri Lanka  
[GitHub profile](https://github.com/HimashMadushanka)
