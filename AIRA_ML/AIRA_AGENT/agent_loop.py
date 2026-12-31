from agent_controller import AIRAAgent


class AgentLoop:

    def __init__(self):

        self.agent = AIRAAgent()

        self.max_cycles = 3

    # ==========================================
    # CHECK WHETHER DECISION IS SUFFICIENT
    # ==========================================

    def decision_is_final(self, decision):

        severity = decision["severity"]

        # Critical decisions are immediately
        # sent for human review.

        if severity == "CRITICAL":

            return True

        # High severity also requires escalation.

        if severity == "HIGH":

            return True

        # Clear zone does not need additional
        # investigation.

        if severity == "CLEAR":

            return True

        return False

    # ==========================================
    # RUN AGENT LOOP
    # ==========================================

    def run(self, zone_id):

        print()
        print("=" * 60)
        print(
            f"AIRA AGENT LOOP STARTED | ZONE: {zone_id}"
        )
        print("=" * 60)

        for cycle in range(
            1,
            self.max_cycles + 1
        ):

            print()
            print(
                f"--------------- CYCLE {cycle} ---------------"
            )

            # ----------------------------------
            # OBSERVE
            # ----------------------------------

            observation = self.agent.observe()

            print()
            print("Observation:")
            print(observation)

            # ----------------------------------
            # SELECT TOOLS
            # ----------------------------------

            selected_tools = (
                self.agent.select_tools(
                    observation
                )
            )

            print()
            print("Selected tools:")

            for tool in selected_tools:

                print(
                    f"  → {tool}"
                )

            # ----------------------------------
            # EXECUTE TOOLS
            # ----------------------------------

            tool_results = (
                self.agent.execute_tools(
                    selected_tools
                )
            )

            # ----------------------------------
            # BUILD SENSOR STATE
            # ----------------------------------

            sensor_state = (
                self.agent.build_sensor_state(
                    observation,
                    tool_results
                )
            )

            print()
            print("Sensor state:")

            print(
                sensor_state.to_dict()
            )

            # ----------------------------------
            # DECISION
            # ----------------------------------

            decision = self.agent.decide(
                sensor_state,
                zone_id
            )

            print()
            print(
                f"Severity: "
                f"{decision['severity']}"
            )

            print(
                f"Action: "
                f"{decision['action']}"
            )

            print(
                f"Confidence: "
                f"{decision['overall_confidence'] * 100:.1f}%"
            )

            # ----------------------------------
            # CHECK FINALITY
            # ----------------------------------

            if self.decision_is_final(
                decision
            ):

                print()
                print(
                    "AIRA: Decision is sufficient."
                )

                self.agent.display_decision(
                    decision
                )

                break

            # ----------------------------------
            # CONTINUE INVESTIGATION
            # ----------------------------------

            print()
            print(
                "AIRA: Evidence is uncertain."
            )

            print(
                "AIRA: Continuing investigation..."
            )

        else:

            print()
            print(
                "AIRA: Maximum investigation "
                "cycles reached."
            )

        print()
        print("=" * 60)
        print("AIRA AGENT LOOP COMPLETE")
        print("=" * 60)


# ==============================================
# MAIN
# ==============================================

def main():

    print()
    print("#" * 60)
    print("#              AIRA AGENTIC AI               #")
    print("#            ITERATIVE DECISION LOOP         #")
    print("#" * 60)

    loop = AgentLoop()

    loop.run(
        "AIRA_ZONE_01"
    )


if __name__ == "__main__":

    main()