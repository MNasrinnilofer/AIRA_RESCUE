from sensor_state import SensorState
from decision_engine import DecisionEngine
from decision_report import DecisionReport
from action_planner import ActionPlanner
from agent_memory import AgentMemory


def run_scenario(name, zone_id, sensor_data, memory):

    print()
    print("=" * 60)
    print(f"SCENARIO: {name}")
    print("=" * 60)

    # ------------------------------------------
    # RECEIVE SENSOR DATA
    # ------------------------------------------

    sensors = SensorState(
        visual_confidence=sensor_data["visual"],
        thermal_confidence=sensor_data["thermal"],
        audio_confidence=sensor_data["audio"],
        radar_confidence=sensor_data["radar"],
        movement_level=sensor_data["movement"],
        posture=sensor_data["posture"]
    )

    print("\nSensor input:")
    print(sensors.to_dict())

    # ------------------------------------------
    # DECISION ENGINE
    # ------------------------------------------

    engine = DecisionEngine()

    decision = engine.evaluate(sensors)

    # ------------------------------------------
    # STORE DECISION IN MEMORY
    # ------------------------------------------

    memory.store(zone_id,decision)

    # ------------------------------------------
    # TEMPORAL REASONING
    # ------------------------------------------

    persistent_threat = (
        memory.consecutive_high_priority(zone_id)
    )

    if persistent_threat:

        decision["severity"] = "CRITICAL"

        decision["action"] = "ESCALATE"

        decision["dwell_time"] = 30

        decision["human_review"] = True

        decision["reason"] += (
            " High-priority evidence has persisted "
            "across multiple decision cycles."
        )

    # ------------------------------------------
    # DECISION REPORT
    # ------------------------------------------

    report = DecisionReport(

        action=decision["action"],

        dwell_time=decision["dwell_time"],

        severity=decision["severity"],

        sensor_confidence=(
            decision["sensor_confidence"]
        ),

        overall_confidence=(
            decision["overall_confidence"]
        ),

        reason=decision["reason"],

        human_review=(
            decision["human_review"]
        )
    )

    report.display()

    # ------------------------------------------
    # ACTION PLANNER
    # ------------------------------------------

    planner = ActionPlanner()

    planner.execute(decision)


# ==================================================
# AIRA TEST SCENARIOS
# ==================================================


scenarios = {

    "CLEAR ZONE": {
        "zone": "A",

        "visual": 0.10,
        "thermal": 0.05,
        "audio": 0.08,
        "radar": 0.10,

        "movement": "UNKNOWN",
        "posture": "UNKNOWN"
    },

    "POSSIBLE SURVIVOR": {
        "zone": "B",

        "visual": 0.65,
        "thermal": 0.40,
        "audio": 0.55,
        "radar": 0.30,

        "movement": "LOW",
        "posture": "SITTING"
    },

    "STRONG SURVIVOR EVIDENCE": {
        "zone": "C",

        "visual": 0.88,
        "thermal": 0.92,
        "audio": 0.81,
        "radar": 0.45,

        "movement": "VERY_LOW",
        "posture": "SITTING"
    },

    "POSSIBLE TRAPPED SURVIVOR": {
        "zone": "D",

        "visual": 0.82,
        "thermal": 0.89,
        "audio": 0.78,
        "radar": 0.76,

        "movement": "VERY_LOW",
        "posture": "LYING"
    }
}


# ==================================================
# START AIRA AGENT
# ==================================================

if __name__ == "__main__":

    print()
    print("#" * 60)
    print("#          AIRA AGENTIC AI SYSTEM")
    print("#" * 60)

    # ------------------------------------------
    # CREATE AGENT MEMORY
    # ------------------------------------------

    memory = AgentMemory(
        max_history=10
    )

    # ------------------------------------------
    # RUN SCENARIOS
    # ------------------------------------------

    for name, sensor_data in scenarios.items():

        run_scenario(
            name,
            sensor_data["zone"],
            sensor_data,
            memory
        )

    # ------------------------------------------
    # DISPLAY MEMORY
    # ------------------------------------------

    memory.display()

    print()
    print("#" * 60)
    print("#       ALL DECISION CYCLES COMPLETE")
    print("#" * 60)