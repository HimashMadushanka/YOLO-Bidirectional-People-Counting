
import cv2
from pathlib import Path


MAX_FILE_SIZE_MB = 25
MAX_DURATION_SECONDS = 15
MAX_WIDTH = 1280
MAX_HEIGHT = 720


def validate_video(video_path):

    video_path = Path(video_path)

    # Check file existence
    if not video_path.exists():
        return False, "Video file not found."

    # Check file size
    size_mb = video_path.stat().st_size / (1024 * 1024)

    if size_mb > MAX_FILE_SIZE_MB:
        return False, "Video must be 25 MB or smaller."

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return False, "Cannot open video file."

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()

    if fps <= 0 or frames <= 0:
        return False, "Invalid video properties."

    duration = frames / fps

    if duration > MAX_DURATION_SECONDS:
        return False, "Video duration must not exceed 15 seconds."

    if width > MAX_WIDTH or height > MAX_HEIGHT:
        return False, "Video resolution must not exceed 720p."

    return True, {
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frames,
        "duration": duration,
        "size_mb": size_mb
    }
