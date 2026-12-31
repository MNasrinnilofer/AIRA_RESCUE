from collections import deque
from datetime import datetime


class AgentMemory:

    def __init__(self, max_history=10):

        self.history = deque(
            maxlen=max_history
        )

    def store(self, zone_id, decision):

        record = {

            "zone": zone_id,

            "timestamp":
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

            "severity":
                decision["severity"],

            "action":
                decision["action"],

            "confidence":
                decision["overall_confidence"]
        }

        self.history.append(record)

    def get_zone_history(self, zone_id):

        return [

            item
            for item in self.history
            if item["zone"] == zone_id

        ]

    def consecutive_high_priority(
        self,
        zone_id
    ):

        zone_history = (
            self.get_zone_history(zone_id)
        )

        if len(zone_history) < 3:

            return False

        last_three = zone_history[-3:]

        high_priority = [
            "HIGH",
            "CRITICAL"
        ]

        return all(

            item["severity"]
            in high_priority

            for item in last_three

        )

    def display(self):

        print()
        print("=" * 60)
        print("                    AIRA MEMORY")
        print("=" * 60)

        if not self.history:

            print("No decisions stored.")

            return

        for item in self.history:

            print(

                f"Zone {item['zone']} | "
                f"{item['timestamp']} | "
                f"{item['severity']:8} | "
                f"{item['action']:15} | "
                f"{item['confidence'] * 100:.1f}%"

            )

        print("=" * 60)