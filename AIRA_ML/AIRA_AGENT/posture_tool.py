import os
import cv2
import numpy as np
import joblib
from ultralytics import YOLO


class PostureTool:

    def __init__(self):

        print("[POSTURE TOOL] Loading posture V2 model...")

        # ==========================================
        # PATHS
        # ==========================================

        base_dir = os.path.dirname(__file__)

        model_path = os.path.join(
            base_dir,
            "posture_model_v2.pkl"
        )

        pose_model_path = os.path.join(
            base_dir,
            "..",
            "yolo11n-pose.pt"
        )

        # ==========================================
        # LOAD POSTURE MODEL
        # ==========================================

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Posture model not found: {model_path}"
            )

        self.posture_model = joblib.load(model_path)

        print("[POSTURE TOOL] V2 posture model loaded.")

        # ==========================================
        # LOAD YOLO POSE MODEL
        # ==========================================

        if not os.path.exists(pose_model_path):
            raise FileNotFoundError(
                f"YOLO pose model not found: {pose_model_path}"
            )

        self.pose_model = YOLO(pose_model_path)

        print("[POSTURE TOOL] YOLO11 pose model loaded.")

        # ==========================================
        # POSTURE LABELS
        # ==========================================

        self.labels = {
            0: "STANDING",
            1: "SITTING",
            2: "LYING"
        }

    # ==========================================
    # EXTRACT YOLO KEYPOINTS
    # ==========================================

    def extract_keypoints(self, frame):

        results = self.pose_model(
            frame,
            verbose=False
        )

        if not results:
            return None

        result = results[0]

        if result.keypoints is None:
            return None

        if len(result.keypoints.xy) == 0:
            return None

        # First detected person
        keypoints = result.keypoints.xy[0].cpu().numpy()

        if keypoints.shape[0] != 17:
            return None

        return keypoints

    # ==========================================
    # NORMALIZE KEYPOINTS
    # SAME METHOD AS AIRA EDGE INTELLIGENCE
    # ==========================================

    def normalize_keypoints(self, keypoints):

        # YOLO COCO keypoints:
        #
        # 0  Nose
        # 1  Left eye
        # 2  Right eye
        # 3  Left ear
        # 4  Right ear
        # 5  Left shoulder
        # 6  Right shoulder
        # 7  Left elbow
        # 8  Right elbow
        # 9  Left wrist
        # 10 Right wrist
        # 11 Left hip
        # 12 Right hip
        # 13 Left knee
        # 14 Right knee
        # 15 Left ankle
        # 16 Right ankle

        left_hip = keypoints[11]
        right_hip = keypoints[12]

        # Hip center
        hip_center = (
            left_hip + right_hip
        ) / 2.0

        # Shift coordinates relative to hip center
        normalized = keypoints - hip_center

        # Shoulder center
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]

        shoulder_center = (
            left_shoulder + right_shoulder
        ) / 2.0

        # Shoulder-to-hip scale
        scale = np.linalg.norm(
            shoulder_center - hip_center
        )

        if scale > 0:
            normalized = normalized / scale

        return normalized.flatten()

    # ==========================================
    # PREDICT POSTURE
    # ==========================================

    def predict_posture(self, keypoints):

        features = self.normalize_keypoints(
            keypoints
        )

        features = features.reshape(1, -1)

        prediction = self.posture_model.predict(
            features
        )[0]

        # Convert NumPy integer to normal Python integer
        prediction = int(prediction)

        posture = self.labels.get(
            prediction,
            "UNKNOWN"
        )

        # Confidence
        confidence = 0.0

        if hasattr(
            self.posture_model,
            "predict_proba"
        ):

            probabilities = (
                self.posture_model.predict_proba(
                    features
                )[0]
            )

            confidence = float(
                np.max(probabilities)
            )

        return {
            "posture": posture,
            "confidence": confidence
        }

    # ==========================================
    # ANALYZE FRAME
    # ==========================================

    def analyze(self, frame):

        if frame is None:

            return {
                "status": "WAITING",
                "posture": "UNKNOWN",
                "confidence": 0.0
            }

        # Extract YOLO keypoints
        keypoints = self.extract_keypoints(
            frame
        )

        if keypoints is None:

            return {
                "status": "NO_PERSON",
                "posture": "UNKNOWN",
                "confidence": 0.0
            }

        # Predict posture
        result = self.predict_posture(
            keypoints
        )

        return {
            "status": "SUCCESS",
            "posture": result["posture"],
            "confidence": result["confidence"]
        }

    # ==========================================
    # CLOSE
    # ==========================================

    def close(self):

        print("[POSTURE TOOL] Closed.")


# ==========================================
# DIRECT TEST
# ==========================================

if __name__ == "__main__":

    print()
    print("==============================================")
    print("        AIRA POSTURE TOOL TEST")
    print("==============================================")

    tool = PostureTool()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print("[ERROR] Camera could not be opened.")

        tool.close()
        exit()

    print()
    print("[CAMERA] Camera started.")
    print("[CAMERA] Press Q to quit.")
    print()

    while True:

        ret, frame = camera.read()

        if not ret:

            print("[ERROR] Could not read camera frame.")
            break

        result = tool.analyze(frame)

        posture = result["posture"]
        confidence = result["confidence"]

        # Display result
        cv2.putText(
            frame,
            f"Posture: {posture}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.2f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "AIRA Posture Tool",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break

    camera.release()
    cv2.destroyAllWindows()

    tool.close()

    print()
    print("[POSTURE TOOL] Test completed.")