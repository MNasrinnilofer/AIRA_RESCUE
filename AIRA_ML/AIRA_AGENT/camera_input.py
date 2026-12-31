import cv2
import time

# ==========================================
# AIRA DRONE CAMERA INPUT
# ==========================================

WIDTH = 640
HEIGHT = 480
FPS = 30


def connect_drone_camera():

    print("\n[AIRA] Searching for drone receiver...")

    for index in range(1, 10):

        print(f"[AIRA] Checking device {index}")

        camera = cv2.VideoCapture(
            index,
            cv2.CAP_DSHOW
        )

        if not camera.isOpened():
            camera.release()
            continue

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        camera.set(cv2.CAP_PROP_FPS, FPS)

        time.sleep(1)

        success, frame = camera.read()

        if success and frame is not None:

            print("[AIRA] Video device detected!")
            print(f"[AIRA] Device index: {index}")

            return camera

        camera.release()

    raise RuntimeError(
        "Drone receiver not detected. "
        "Check USB connection and video signal."
    )