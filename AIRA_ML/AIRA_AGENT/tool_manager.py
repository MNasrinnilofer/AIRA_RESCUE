import sys
from pathlib import Path

# --------------------------------------------------
# ROOT PROJECT PATH
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# --------------------------------------------------
# IMPORT TOOLS
# --------------------------------------------------

from posture_tool import PostureTool
from movement_tool import MovementTool
from aira_voice_interaction import listen, speak


class ToolManager:

    def __init__(self):

        print()
        print("=" * 46)
        print("          AIRA TOOL MANAGER")
        print("=" * 46)

        # -------------------------
        # POSTURE
        # -------------------------

        print("[TOOLS] Loading posture tool...")

        self.posture = PostureTool()

        print("[TOOLS] Posture tool ready.")

        # -------------------------
        # MOVEMENT
        # -------------------------

        print("[TOOLS] Loading movement tool...")

        self.movement = MovementTool()

        print("[TOOLS] Movement tool ready.")

        # -------------------------
        # COMPLETE
        # -------------------------

        print("[TOOLS] All tools initialized.")

    # ==================================================
    # POSTURE TOOL
    # ==================================================

    def posture_tool(self, frame):

        return self.posture.analyze(frame)

    # ==================================================
    # MOVEMENT TOOL
    # ==================================================

    def movement_tool(self, frame):

        return self.movement.analyze(frame)

    # ==================================================
    # AUDIO TOOL
    # ==================================================

    def audio_tool(self, **kwargs):

        print()
        print("Audio: Running audio assessment...")

        # Temporary simulated audio result.
        # Real audio ML model will be connected later.

        return {
            "status": "SIMULATED",
            "audio_confidence": 0.76,
            "classification": "distress_sound"
        }

    # ==================================================
    # VOICE TOOL
    # ==================================================

    def voice_tool(self, **kwargs):

        print()
        print("AIRA VOICE INTERACTION")
        print("----------------------")

        # -------------------------
        # ASK SURVIVOR
        # -------------------------

        speak(
            "Are you able to respond?"
        )

        # -------------------------
        # LISTEN
        # -------------------------

        response = listen()

        # -------------------------
        # NO RESPONSE
        # -------------------------

        if not response:

            return {
                "status": "UNKNOWN",
                "response": "",
                "voice_confidence": 0.0,
                "classification": "no_response"
            }

        # -------------------------
        # RESPONSE KEYWORDS
        # -------------------------

        positive_words = [
            "yes",
            "yeah",
            "yep",
            "i can",
            "okay",
            "fine",
            "good"
        ]

        negative_words = [
            "no",
            "can't",
            "cannot",
            "help",
            "hurt",
            "injured"
        ]

        # -------------------------
        # RESPONSIVE
        # -------------------------

        if any(
            word in response
            for word in positive_words
        ):

            speak(
                "Thank you. "
                "Please remain calm."
            )

            classification = "responsive"

        # -------------------------
        # NEEDS ASSISTANCE
        # -------------------------

        elif any(
            word in response
            for word in negative_words
        ):

            speak(
                "I understand. "
                "Please remain calm. "
                "Help is being coordinated."
            )

            classification = "needs_assistance"

        # -------------------------
        # UNKNOWN
        # -------------------------

        else:

            speak(
                "I could not clearly "
                "understand your response."
            )

            classification = "unknown"

        # -------------------------
        # RETURN RESULT
        # -------------------------

        return {
            "status": "SUCCESS",
            "response": response,
            "voice_confidence": 1.0,
            "classification": classification
        }

    # ==================================================
    # LOCATION TOOL
    # ==================================================

    def location_tool(self, **kwargs):

        print()
        print("Location: Reading current zone...")

        # Temporary simulated GPS result.
        # Pixhawk/GPS integration will be connected later.

        return {
            "status": "SIMULATED",
            "zone_id": "AIRA_ZONE_01",
            "latitude": 12.9716,
            "longitude": 79.1580
        }


# ======================================================
# DIRECT TOOL MANAGER TEST
# ======================================================

if __name__ == "__main__":

    print()
    print("=" * 46)
    print("        AIRA TOOL MANAGER TEST")
    print("=" * 46)

    tools = ToolManager()

    # -------------------------
    # TEST AUDIO
    # -------------------------

    print()
    print("Testing audio tool...")

    audio_result = tools.audio_tool()

    print(
        "Audio result:",
        audio_result
    )

    # -------------------------
    # TEST LOCATION
    # -------------------------

    print()
    print("Testing location tool...")

    location_result = tools.location_tool()

    print(
        "Location result:",
        location_result
    )

    # -------------------------
    # COMPLETE
    # -------------------------

    print()
    print("Tool Manager test complete.")