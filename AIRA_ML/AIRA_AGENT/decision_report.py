from datetime import datetime
import uuid


class DecisionReport:

    def __init__(
        self,
        action,
        dwell_time,
        severity,
        sensor_confidence,
        overall_confidence,
        reason,
        human_review
    ):

        self.decision_id = str(uuid.uuid4())[:8]

        self.timestamp = (
            datetime.now()
            .strftime("%Y-%m-%d %H:%M:%S")
        )

        self.action = action
        self.dwell_time = dwell_time
        self.severity = severity

        self.sensor_confidence = sensor_confidence
        self.overall_confidence = overall_confidence

        self.reason = reason
        self.human_review = human_review

    def display(self):

        print()
        print("=" * 50)
        print("          AIRA DECISION REPORT")
        print("=" * 50)

        print(f"Decision ID : {self.decision_id}")
        print(f"Timestamp   : {self.timestamp}")

        print("-" * 50)

        print(f"Action      : {self.action}")
        print(f"Dwell Time  : {self.dwell_time} seconds")
        print(f"Severity    : {self.severity}")

        print("-" * 50)

        print("Sensor Evidence:")

        for sensor, confidence in self.sensor_confidence.items():

            print(
                f"  {sensor.capitalize():8}: "
                f"{confidence * 100:.1f}%"
            )

        print()

        print(
            f"Overall Confidence: "
            f"{self.overall_confidence * 100:.1f}%"
        )

        print("-" * 50)

        print("Reason:")
        print(self.reason)

        print()

        print(
            "Human Review:",
            "REQUIRED" if self.human_review
            else "NOT REQUIRED"
        )

        print("=" * 50)