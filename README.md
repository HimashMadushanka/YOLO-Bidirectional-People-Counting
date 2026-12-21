# People Detection, Tracking & Bidirectional Counting

A Streamlit application that detects and tracks people in uploaded videos, then counts confirmed crossings of a configurable line as **IN** or **OUT**.

[Open the hosted app](https://countflow.streamlit.app/)

## Features

- Person detection with Ultralytics YOLO and tracking with ByteTrack
- Adjustable counting line, entry direction, safety distance, and confirmation frames
- Separate IN and OUT totals with a crossing event log
- Annotated video preview and downloads for the processed video and event CSV

## How it works

Upload an MP4, set the counting options, and start processing. YOLO detects people in each frame; ByteTrack assigns track IDs. A crossing is recorded when a tracked person moves beyond the line's hysteresis zone and stays on the new side for the configured number of observed frames. Each upload starts a fresh count.

## Project structure

```text
.
├── app/
│   └── app.py
├── src/
│   └── counter.py
├── notebook/
│   ├── 01_Setup.ipynb
│   ├── 02_Video_Processing.ipynb
│   ├── 03_YOLO_Detection.ipynb
│   ├── 04_Person_Tracking.ipynb
│   ├── 05_IN_OUT_Counting.ipynb
│   ├── 06_Full_Pipeline.ipynb
│   ├── 07_Testing.ipynb
│   ├── 10_Improve_Counting_Accuracy.ipynb
│   ├── 11_Integrate_Improved_Counter.ipynb
│   └── 12_Final_Validation.ipynb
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

Install dependencies and launch:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

The app loads the included `models/yolov8n.pt` weights, so startup does not depend on downloading model files from GitHub.

## Notes

Counting quality depends on video clarity, camera angle, occlusion, and tracking continuity. Place the line where people are visible and avoid areas where they overlap heavily. Review crossing events when accurate totals matter.

## Author

**K. Himash Madushanka**  
BSc (Hons) Data Science Undergraduate, Sabaragamuwa University of Sri Lanka  
[GitHub](https://github.com/HimashMadushanka) · [Live app](https://countflow.streamlit.app/)


