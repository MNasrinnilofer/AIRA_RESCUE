# AIRA Agent Configuration

SEVERITY_LEVELS = {
    0: "CLEAR",
    1: "LOW",
    2: "MODERATE",
    3: "HIGH",
    4: "CRITICAL"
}

ACTIONS = [
    "RESUME_SEARCH",
    "HOVER",
    "REPOSITION",
    "ESCALATE"
]

# Minimum confidence for human review
HUMAN_REVIEW_THRESHOLD = 0.70

# Dwell times in seconds
DWELL_TIMES = {
    "CLEAR": 0,
    "LOW": 5,
    "MODERATE": 10,
    "HIGH": 20,
    "CRITICAL": 30
}
SENSOR_WEIGHTS = {
    "visual": 0.35,
    "thermal": 0.20,
    "audio": 0.30,
    "radar":0.15
}