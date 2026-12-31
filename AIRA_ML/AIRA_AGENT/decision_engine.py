from config import DWELL_TIMES, HUMAN_REVIEW_THRESHOLD, SENSOR_WEIGHTS

class DecisionEngine:
    def evaluate(self, sensor_state):
        sensors = sensor_state.to_dict()

        visual = sensors["visual"]
        thermal = sensors["thermal"]
        audio = sensors["audio"]
        radar = sensors["radar"]

        movement = sensors["movement"]
        posture = sensors["posture"]
        voice = sensors.get("voice", "unknown")

        sensor_values = {
            "visual": visual,
            "thermal": thermal,
            "audio": audio,
            "radar": radar
        }

        weighted_confidence = (
            visual * SENSOR_WEIGHTS["visual"]
            + thermal * SENSOR_WEIGHTS["thermal"]
            + audio * SENSOR_WEIGHTS["audio"]
            + radar * SENSOR_WEIGHTS["radar"]
        )

        evidence = []

        for name, value in sensor_values.items():
            if value >= 0.70:
                evidence.append("strong " + name)
            elif value >= 0.50:
                evidence.append("moderate " + name)

        if evidence:
            evidence_text = "Detected " + ", ".join(evidence) + "."
        else:
            evidence_text = "No meaningful sensor evidence detected."

        if voice == "responsive":
            voice_text = "Survivor responded to AIRA and appears responsive."
        elif voice == "needs_assistance":
            voice_text = "Survivor reported needing assistance."
        elif voice == "no_response":
            voice_text = "No verbal response was detected."
        else:
            voice_text = "Survivor response could not be classified."

        severity = "LOW"
        action = "HOVER"
        human_review = False

        reason = (
            evidence_text
            + " Posture is "
            + posture
            + " and movement level is "
            + movement
            + ". "
            + voice_text
            + " AIRA recommends hover."
        )

        return {
            "action": action,
            "dwell_time": DWELL_TIMES["LOW"],
            "severity": severity,
            "sensor_confidence": sensor_values,
            "overall_confidence": weighted_confidence,
            "reason": reason,
            "human_review": human_review
        }
