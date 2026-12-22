# People Detection & Door-Zone Counting

A Streamlit computer-vision app that detects and tracks people, then estimates entry and exit movements through configured doorway zones.

**Live app:** [countflow.streamlit.app](https://countflow.streamlit.app/)
**Source repository:** [GitHub](https://github.com/HimashMadushanka/YOLO-Bidirectional-People-Counting)

## Features

- Person detection with Ultralytics YOLOv8n and tracking with ByteTrack
- Two adjustable rectangular door zones with independent movement axes and interior sides
- Directional IN/OUT events after a tracked person crosses a full zone
- Green, red, and yellow person boxes for IN, OUT, and not-yet-classified tracks
- Processing progress, totals, event history, annotated-video preview, and downloads
- New counter and tracker state for each processing run

## How counting works

The app uses rectangular doorway zones rather than a drawn counting line or frame-edge disappearance. Each zone has a movement axis and an interior side. A person must be tracked on one side of the zone and then confirmed on the other side. Movement toward the configured interior side counts as **IN**; movement away counts as **OUT**.

Place each zone over an actual doorway or passage, including the full path people use. For cameras with more than two entrances, or doors with different directions, adapt the zones for that camera. The default positions are starting points and must be checked against the uploaded video preview.

Counts are estimates. Occlusion, missed detections, small or distant people, and track ID switches can cause missed or duplicate events. The app cannot guarantee 100% accuracy. Compare the event CSV and annotated video with manually verified counts before relying on totals.

## Video requirements

| Requirement | Limit |
|---|---:|
| Upload format | MP4 |
| File size | 25 MB maximum |
| Duration | 15 seconds maximum |
| Resolution | 1280 × 720 maximum |

OpenCV must be able to open the file and read valid frame properties; an `.mp4` extension alone is not sufficient.

## Project structure

```text
.
├── app/app.py                 # Streamlit interface and processing pipeline
├── src/
│   ├── counter.py             # Door-zone counting logic
│   ├── video_validator.py     # Video validation
│   └── bytetrack.yaml         # Tracker configuration
├── models/yolov8n.pt          # Pretrained detector weights
├── notebook/                  # Development notebooks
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

Activate and install:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app/app.py
```

Keep `models/yolov8n.pt` in the deployed repository. The app loads this local file and does not need to download model weights at startup.

## Deploy

For Streamlit Community Cloud, select this repository and set `app/app.py` as the entry point. Commit and push the app, counter, validator, tracker configuration, model weights, `requirements.txt`, and `runtime.txt` before deploying or rebooting.

## Testing report

Fill expected counts only after manually reviewing each original clip. Fill actual counts from a particular run and compare its event CSV with the clip. Do not present unverified values as results.

| Video | Expected IN | Actual IN | Expected OUT | Actual OUT | Notes |
|---|---:|---:|---:|---:|---|
| Video 1 | Pending verification | Pending verification | Pending verification | Pending verification | Audit video and CSV |
| Video 2 | Pending verification | Pending verification | Pending verification | Pending verification | Audit video and CSV |

Recommended checks include valid and invalid uploads, each file limit, fresh counts on consecutive runs, playable output video, and agreement between dashboard totals and CSV events.

## Technologies

Python, Streamlit, Ultralytics YOLO, ByteTrack, OpenCV, NumPy, pandas, and Jupyter Notebook.

## AI tools disclosure

ChatGPT was used for coding assistance, debugging, and documentation drafting. The project uses pretrained YOLOv8n weights and the ByteTrack method; no custom model training is claimed. Review and attribute external packages, model weights, and reused code according to their licenses and course requirements.

## Author

**K. Himash Madushanka**
BSc (Hons) Data Science Undergraduate, Sabaragamuwa University of Sri Lanka
[GitHub profile](https://github.com/HimashMadushanka)
