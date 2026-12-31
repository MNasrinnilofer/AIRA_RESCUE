from ultralytics import YOLO
import cv2
import numpy as np
import time

# ============================================================
# AIRA - RGB TO PSEUDO-THERMAL DEMONSTRATION
# ============================================================

# Load YOLO segmentation model
model = YOLO("yolo11n-seg.pt")

# Open camera
# 0 = laptop webcam for now
# Later we can replace this with the phone/VTOL camera stream
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print("======================================")
print(" AIRA PSEUDO-THERMAL VISION STARTED")
print("======================================")
print("Press Q to quit.")

# FPS variables
previous_time = time.time()

while True:

    # --------------------------------------------------------
    # Capture frame
    # --------------------------------------------------------
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera frame.")
        break

    # Mirror the camera like a normal selfie camera
    frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]

    # --------------------------------------------------------
    # Run YOLO segmentation
    # --------------------------------------------------------
    results = model(
        frame,
        verbose=False,
        conf=0.50
    )

    # --------------------------------------------------------
    # Create dark/cool background
    # --------------------------------------------------------
    output = np.zeros_like(frame)

    # BGR format
    # Dark blue/purple background
    output[:, :] = (70, 15, 35)

    # --------------------------------------------------------
    # Process detected people
    # --------------------------------------------------------
    if results[0].masks is not None:

        masks = results[0].masks.data.cpu().numpy()
        boxes = results[0].boxes

        for i, mask in enumerate(masks):

            # Class ID
            class_id = int(boxes[i].cls[0])

            # Confidence
            confidence = float(boxes[i].conf[0])

            # COCO class 0 = person
            if class_id != 0:
                continue

            if confidence < 0.50:
                continue

            # ------------------------------------------------
            # Resize mask to camera resolution
            # ------------------------------------------------
            mask = cv2.resize(
                mask,
                (width, height),
                interpolation=cv2.INTER_NEAREST
            )

            # Convert to binary mask
            mask = (mask > 0.5).astype(np.uint8)

            # ------------------------------------------------
            # Bounding box
            # ------------------------------------------------
            x1, y1, x2, y2 = map(
                int,
                boxes[i].xyxy[0]
            )

            # Keep coordinates inside frame
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            # ------------------------------------------------
            # Create synthetic heat source
            # ------------------------------------------------

            # Center of detected person
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Size of heat region
            sigma_x = max((x2 - x1) * 0.45, 1)
            sigma_y = max((y2 - y1) * 0.45, 1)

            # Coordinate grid
            Y, X = np.ogrid[:height, :width]

            # Gaussian heat distribution
            heat = np.exp(
                -(
                    ((X - cx) ** 2) / (2 * sigma_x ** 2)
                    +
                    ((Y - cy) ** 2) / (2 * sigma_y ** 2)
                )
            )

            # Convert heat to 0-255
            heat = (heat * 255).astype(np.uint8)

            # ------------------------------------------------
            # Convert heat intensity to thermal colors
            # ------------------------------------------------
            thermal = cv2.applyColorMap(
                heat,
                cv2.COLORMAP_JET
            )

            # ------------------------------------------------
            # Apply thermal effect ONLY to person
            # ------------------------------------------------
            output[mask == 1] = thermal[mask == 1]

            # ------------------------------------------------
            # Person outline
            # ------------------------------------------------
            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            cv2.drawContours(
                output,
                contours,
                -1,
                (0, 255, 255),
                2
            )

            # ------------------------------------------------
            # Detection label
            # ------------------------------------------------
            label = f"SURVIVOR {confidence * 100:.1f}%"

            cv2.putText(
                output,
                label,
                (x1, max(y1 - 12, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

    # ========================================================
    # FPS CALCULATION
    # ========================================================

    current_time = time.time()

    fps = 1 / max(
        current_time - previous_time,
        0.001
    )

    previous_time = current_time

    # ========================================================
    # AIRA UI
    # ========================================================

    # Header
    cv2.rectangle(
        output,
        (0, 0),
        (width, 60),
        (20, 20, 20),
        -1
    )

    cv2.putText(
        output,
        "AIRA | PSEUDO-THERMAL VISION",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )

    # FPS
    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (width - 130, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    # Bottom status bar
    cv2.rectangle(
        output,
        (0, height - 45),
        (width, height),
        (20, 20, 20),
        -1
    )

    cv2.putText(
        output,
        "RGB CAMERA | AI ANALYSIS ACTIVE",
        (20, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------
    cv2.imshow(
        "AIRA - Live Pseudo-Thermal Vision",
        output
    )

    # --------------------------------------------------------
    # Quit with Q
    # --------------------------------------------------------
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()

print("AIRA system stopped.")