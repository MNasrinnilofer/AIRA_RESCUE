class SensorState:

    def __init__(
        self,
        visual_confidence=0.0,
        thermal_confidence=0.0,
        audio_confidence=0.0,
        radar_confidence=0.0,
        movement_level="UNKNOWN",
        posture="UNKNOWN",
        voice="unknown"
    ):

        self.visual_confidence = visual_confidence
        self.thermal_confidence = thermal_confidence
        self.audio_confidence = audio_confidence
        self.radar_confidence = radar_confidence

        self.movement_level = movement_level
        self.posture = posture

        self.voice = voice

    def to_dict(self):

        return {

            "visual":
                self.visual_confidence,

            "thermal":
                self.thermal_confidence,

            "audio":
                self.audio_confidence,

            "radar":
                self.radar_confidence,

            "movement":
                self.movement_level,

            "posture":
                self.posture,

            "voice":
                self.voice
        }