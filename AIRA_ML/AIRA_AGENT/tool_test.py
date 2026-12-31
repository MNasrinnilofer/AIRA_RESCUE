from tool_manager import ToolManager


def main():

    print()
    print("=" * 50)
    print("       AIRA TOOL MANAGER TEST")
    print("=" * 50)

    tools = ToolManager()

    # Camera
    result = tools.call_tool(
        "camera"
    )

    print("Result:", result)

    # Posture
    result = tools.call_tool(
        "posture"
    )

    print("Result:", result)

    # Movement
    result = tools.call_tool(
        "movement"
    )

    print("Result:", result)

    # Audio
    result = tools.call_tool(
        "audio"
    )

    print("Result:", result)

    # Voice
    result = tools.call_tool(
        "voice",
        message="Are you able to respond?"
    )

    print("Result:", result)

    # Location
    result = tools.call_tool(
        "location"
    )

    print("Result:", result)

    print()
    print("=" * 50)
    print("       TOOL TEST COMPLETE")
    print("=" * 50)


if __name__ == "__main__":

    main()