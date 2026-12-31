class ActionPlanner:

    def execute(self, decision):

        action = decision["action"]

        print()
        print("AIRA ACTION PLANNER")
        print("-------------------")

        if action == "RESUME_SEARCH":

            print(
                "Action: Resume autonomous search pattern."
            )

        elif action == "HOVER":

            print(
                "Action: Hover over current zone "
                "for further assessment."
            )

        elif action == "REPOSITION":

            print(
                "Action: Reposition drone for "
                "better sensor coverage."
            )

        elif action == "ESCALATE":

            print(
                "Action: Escalate incident "
                "to human operator."
            )

        else:

            print("Unknown action.")