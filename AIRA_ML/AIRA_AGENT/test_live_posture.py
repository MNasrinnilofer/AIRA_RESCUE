import cv2

from posture_tool import PostureTool


print("==============================================")
print("        AIRA LIVE POSTURE TEST")
print("==============================================")
print("Press Q to quit.")
print()


# ==========================================
# LOAD POSTURE TOOL
# ==========================================

posture_tool = PostureTool()


# ==========================================
# OPEN CAMERA
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("ERROR: Could not open camera.")

    posture_tool.close()

    exit()


print("Camera started.")
print()


# ==========================================
# LIVE LOOP
# ==========================================

while True:

    success, frame = camera.read()

    if not success:

        print(
            "ERROR: Could not read camera."
        )

        break

    # --------------------------------------
    # Analyze posture
    # --------------------------------------

    result = posture_tool.analyze(
        frame
    )

    posture = result.get(
        "posture",
        "UNKNOWN"
    )

    confidence = result.get(
        "confidence",
        0.0
    )

    # --------------------------------------
    # Display information
    # --------------------------------------

    text = (
        f"Posture: {posture}   "
        f"Confidence: "
        f"{confidence * 100:.1f}%"
    )

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    # --------------------------------------
    # Show camera
    # --------------------------------------

    cv2.imshow(
        "AIRA Live Posture Detection",
        frame
    )

    # --------------------------------------
    # Q = quit
    # --------------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break


# ==========================================
# CLEANUP
# ==========================================

camera.release()

cv2.destroyAllWindows()

posture_tool.close()

print()
print("==============================================")
print("AIRA LIVE POSTURE TEST FINISHED")
print("==============================================")