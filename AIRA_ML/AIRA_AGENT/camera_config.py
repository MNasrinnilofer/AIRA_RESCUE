# ==========================================
# AIRA VIDEO INPUT CONFIGURATION
# ==========================================

import cv2

# Available modes:
# "WEBCAM" = Laptop camera
# "DRONE"  = SkyDroid OTG receiver

VIDEO_MODE = "WEBCAM"

# Device indices
WEBCAM_INDEX = 0
DRONE_INDEX = 1

# Video resolution
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Frame rate target
CAMERA_FPS = 30


def connect_camera():

    if VIDEO_MODE == "WEBCAM":
        index = WEBCAM_INDEX

    elif VIDEO_MODE == "DRONE":
        index = DRONE_INDEX

    else:
        raise ValueError("Invalid AIRA video mode")

    camera = cv2.VideoCapture(
        index,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        raise RuntimeError(
            f"Could not connect to {VIDEO_MODE}"
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    return camera