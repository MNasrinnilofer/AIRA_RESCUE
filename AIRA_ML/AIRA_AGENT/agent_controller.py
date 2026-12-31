import cv2
import requests
import numpy as np

from tool_manager import ToolManager
from decision_engine import DecisionEngine
from action_planner import ActionPlanner
from agent_memory import AgentMemory
from decision_report import DecisionReport
from sensor_state import SensorState


# ============================================================
# GET FRAME FROM FASTAPI BACKEND
# ============================================================

def get_camera_frame():

    response = requests.get(
        "http://127.0.0.1:8000/camera_snapshot",
        timeout=5
    )

    response.raise_for_status()

    arr = np.frombuffer(
        response.content,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        arr,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        raise RuntimeError(
            "Could not decode camera frame from backend."
        )

    return frame


# ============================================================
# AIRA AGENT
# ============================================================

class AIRAAgent:

    def __init__(self):

        print()
        print("=" * 46)
        print("          AIRA AI AGENT INITIALIZING")
        print("=" * 46)

        self.tools = ToolManager()
        self.decision_engine = DecisionEngine()
        self.action_planner = ActionPlanner()
        self.memory = AgentMemory(max_history=10)

        print("[AGENT] All components initialized.")

    # ========================================================
    # OBSERVE
    # ========================================================

    def observe(self):

        print()
        print("=" * 46)
        print("             AIRA AGENT CYCLE")
        print("=" * 46)

        print("[AGENT] Observing environment...")

        audio_result = self.tools.audio_tool()

        audio_confidence = audio_result.get(
            "audio_confidence",
            0.0
        )

        print(
            f"[AGENT] Audio confidence: "
            f"{audio_confidence:.2f}"
        )

        print(
            f"[AGENT] Audio type: "
            f"{audio_result.get('classification', 'unknown')}"
        )

        return audio_confidence

    # ========================================================
    # CONNECT TO BACKEND CAMERA
    # ========================================================

    def open_camera(self):

        print(
            "[AGENT] Connecting to backend camera..."
        )

        try:

            frame = get_camera_frame()

            if frame is None:

                print(
                    "[AGENT] ERROR: "
                    "Camera frame unavailable."
                )

                return None

            print(
                "[AGENT] Backend camera connected."
            )

            # Return a simple connection flag.
            # FastAPI owns the physical camera.
            return True

        except requests.RequestException as e:

            print(
                "[AGENT] ERROR: "
                "Could not connect to backend camera."
            )

            print(e)

            return None

        except Exception as e:

            print(
                "[AGENT] ERROR: "
                "Camera initialization failed."
            )

            print(e)

            return None

    # ========================================================
    # CAPTURE FRAME FROM BACKEND
    # ========================================================

    def capture_frame(self, camera):

        if camera is None:

            return None

        try:

            frame = get_camera_frame()

            return frame

        except requests.RequestException as e:

            print(
                "[AGENT] ERROR: "
                "Failed to get camera frame."
            )

            print(e)

            return None

        except Exception as e:

            print(
                "[AGENT] ERROR: "
                "Camera frame processing failed."
            )

            print(e)

            return None

    # ========================================================
    # SELECT TOOLS
    # ========================================================

    def select_tools(
        self,
        visual_confidence,
        audio_confidence
    ):

        selected_tools = []

        if visual_confidence >= 0.30:

            selected_tools.append("posture")
            selected_tools.append("movement")

        if audio_confidence >= 0.50:

            selected_tools.append("voice")

        selected_tools.append("location")

        print()

        print(
            f"[AGENT] Selected tools: "
            f"{selected_tools}"
        )

        return selected_tools

    # ========================================================
    # EXECUTE TOOLS
    # ========================================================

    def execute_tools(
        self,
        selected_tools,
        camera
    ):

        print()
        print("[AGENT] Executing selected tools...")

        results = {}

        # ----------------------------------------------------
        # POSTURE
        # ----------------------------------------------------

        if "posture" in selected_tools:

            print()
            print(
                "[AGENT] Capturing camera frame..."
            )

            frame = self.capture_frame(camera)

            if frame is not None:

                print(
                    "[AGENT] Camera frame captured."
                )

                result = self.tools.posture_tool(
                    frame
                )

                results["posture"] = result

                print(
                    f"[AGENT] Posture result: "
                    f"{result}"
                )

            else:

                results["posture"] = {
                    "status": "FAILED",
                    "posture": "UNKNOWN",
                    "confidence": 0.0
                }

        # ----------------------------------------------------
        # MOVEMENT
        # ----------------------------------------------------

        if "movement" in selected_tools:

            print()
            print(
                "[AGENT] Capturing frames "
                "for movement analysis..."
            )

            movement_result = None

            for i in range(15):

                movement_frame = (
                    self.capture_frame(camera)
                )

                if movement_frame is None:

                    print(
                        f"[AGENT] Movement frame "
                        f"{i + 1}/15 failed."
                    )

                    continue

                movement_result = (
                    self.tools.movement_tool(
                        movement_frame
                    )
                )

                print(
                    f"[AGENT] Movement frame "
                    f"{i + 1}/15: "
                    f"{movement_result}"
                )

                # Small delay between frames.
                cv2.waitKey(100)

            if movement_result is not None:

                results["movement"] = movement_result

                print()

                print(
                    f"[AGENT] Final movement result: "
                    f"{movement_result}"
                )

            else:

                results["movement"] = {
                    "success": False,
                    "movement": "UNKNOWN",
                    "confidence": 0.0,
                    "score": 0.0
                }

        # ----------------------------------------------------
        # VOICE
        # ----------------------------------------------------

        if "voice" in selected_tools:

            result = self.tools.voice_tool()

            results["voice"] = result

            print(
                f"[AGENT] Voice result: "
                f"{result}"
            )

        # ----------------------------------------------------
        # LOCATION
        # ----------------------------------------------------

        if "location" in selected_tools:

            result = self.tools.location_tool()

            results["location"] = result

            print(
                f"[AGENT] Location result: "
                f"{result}"
            )

        return results

    # ========================================================
    # BUILD SENSOR STATE
    # ========================================================

    def build_sensor_state(
        self,
        audio_confidence,
        results
    ):

        posture_result = results.get(
            "posture",
            {}
        )

        movement_result = results.get(
            "movement",
            {}
        )

        voice_result = results.get(
            "voice",
            {}
        )

        visual_confidence = posture_result.get(
            "confidence",
            0.0
        )

        posture = posture_result.get(
            "posture",
            "UNKNOWN"
        )

        movement = movement_result.get(
            "movement",
            "UNKNOWN"
        )

        voice = voice_result.get(
            "classification",
            "unknown"
        )

        sensor_state = SensorState(
            visual_confidence=visual_confidence,
            thermal_confidence=0.50,
            audio_confidence=audio_confidence,
            radar_confidence=0.30,
            movement_level=movement,
            posture=posture,
            voice=voice
        )

        print()
        print("[AGENT] Sensor state:")

        print(
            sensor_state.to_dict()
        )

        return sensor_state

    # ========================================================
    # DECISION
    # ========================================================

    def decide(
        self,
        zone_id,
        sensor_state
    ):

        print()
        print(
            "[AGENT] Running decision engine..."
        )

        decision = self.decision_engine.evaluate(
            sensor_state
        )

        self.memory.store(
            zone_id,
            decision
        )

        consecutive = (
            self.memory.consecutive_high_priority(
                zone_id
            )
        )

        if consecutive >= 2:

            decision["severity"] = "CRITICAL"

            decision["action"] = "ESCALATE"

            decision["dwell_time"] = 30

            decision["human_review"] = True

            decision["reason"] += (
                " High-priority condition persisted "
                "across multiple observations."
            )

        # ----------------------------------------------------
        # SURVIVOR DETECTION
        # ----------------------------------------------------

        posture = sensor_state.posture

        survivor_detected = (
            posture in [
                "STANDING",
                "SITTING",
                "LYING"
            ]
        )

        # ----------------------------------------------------
        # SEND RESULT TO BACKEND
        # ----------------------------------------------------

        agent_payload = {

            "survivor_detected":
                survivor_detected,

            "confidence":
                decision["overall_confidence"],

            "posture":
                sensor_state.posture,

            "movement":
                sensor_state.movement_level,

            "voice":
                sensor_state.voice,

            "severity":
                decision["severity"],

            "action":
                decision["action"],

            "human_review":
                decision["human_review"],

            "mission_id":
                "AIRA-001"
        }

        print()
        print(
            "[AGENT] Sending ML result to backend..."
        )

        try:

            response = requests.post(
                "http://127.0.0.1:8000/agent/result",
                json=agent_payload,
                timeout=5
            )

            response.raise_for_status()

            print(
                "[AGENT] Backend response:"
            )

            print(
                response.json()
            )

            print(
                "[AGENT] ML result successfully sent."
            )

        except requests.RequestException as e:

            print(
                "[AGENT] Backend connection failed:"
            )

            print(e)

        return decision

    # ========================================================
    # DISPLAY DECISION
    # ========================================================

    def display_decision(
        self,
        decision
    ):

        print()
        print("=" * 46)
        print("             AIRA FINAL DECISION")
        print("=" * 46)

        print(
            f"Severity       : "
            f"{decision['severity']}"
        )

        print(
            f"Action         : "
            f"{decision['action']}"
        )

        print(
            f"Confidence     : "
            f"{decision['overall_confidence']:.2f}"
        )

        print(
            f"Dwell Time     : "
            f"{decision['dwell_time']} sec"
        )

        print(
            f"Human Review   : "
            f"{decision['human_review']}"
        )

        print(
            f"Reason         : "
            f"{decision['reason']}"
        )

        print("=" * 46)

        report = DecisionReport(
            decision["action"],
            decision["dwell_time"],
            decision["severity"],
            decision["sensor_confidence"],
            decision["overall_confidence"],
            decision["reason"],
            decision["human_review"]
        )

        report.display()

        self.action_planner.execute(
            decision
        )

    # ========================================================
    # RUN AGENT
    # ========================================================

    def run(self):

        audio_confidence = self.observe()

        camera = self.open_camera()

        if camera is None:

            return

        # ----------------------------------------------------
        # INITIAL FRAME
        # ----------------------------------------------------

        frame = self.capture_frame(camera)

        if frame is None:

            print(
                "[AGENT] Could not obtain "
                "initial camera frame."
            )

            return

        # ----------------------------------------------------
        # INITIAL POSTURE
        # ----------------------------------------------------

        posture_result = (
            self.tools.posture_tool(
                frame
            )
        )

        visual_confidence = (
            posture_result.get(
                "confidence",
                0.0
            )
        )

        print(
            f"[AGENT] Visual confidence: "
            f"{visual_confidence:.2f}"
        )

        # ----------------------------------------------------
        # TOOL SELECTION
        # ----------------------------------------------------

        selected_tools = (
            self.select_tools(
                visual_confidence,
                audio_confidence
            )
        )

        # Reuse initial posture result.

        results = {
            "posture": posture_result
        }

        # ----------------------------------------------------
        # REMOVE ALREADY EXECUTED POSTURE TOOL
        # ----------------------------------------------------

        remaining_tools = [
            tool
            for tool in selected_tools
            if tool != "posture"
        ]

        # ----------------------------------------------------
        # EXECUTE REMAINING TOOLS
        # ----------------------------------------------------

        remaining_results = (
            self.execute_tools(
                remaining_tools,
                camera
            )
        )

        results.update(
            remaining_results
        )

        # ----------------------------------------------------
        # SENSOR STATE
        # ----------------------------------------------------

        sensor_state = (
            self.build_sensor_state(
                audio_confidence,
                results
            )
        )

        # ----------------------------------------------------
        # DECISION
        # ----------------------------------------------------

        decision = self.decide(
            "AIRA_ZONE_01",
            sensor_state
        )

        # ----------------------------------------------------
        # DISPLAY FINAL RESULT
        # ----------------------------------------------------

        self.display_decision(
            decision
        )

        # ----------------------------------------------------
        # CAMERA IS NOT RELEASED HERE
        # ----------------------------------------------------
        #
        # FastAPI owns Camera 0.
        #

        print()
        print(
            "[AGENT] Camera remains managed "
            "by FastAPI backend."
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    agent = AIRAAgent()

    agent.run()