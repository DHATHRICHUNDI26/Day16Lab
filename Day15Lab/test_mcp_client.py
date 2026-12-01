
import asyncio
import sys
from pathlib import Path

from langgraph.types import Command
from mcp_client import run_mcp_client


DAY14_PATH = (
    Path(__file__).resolve().parents[2]
    / "Day14"
    / "Day14Lab"
)

sys.path.insert(0, str(DAY14_PATH))

from agent.graph import build_graph


async def main():

    async with run_mcp_client() as mcp_session:

        graph = build_graph(mcp_session)

        config = {
            "configurable": {
                "thread_id": "day15-helpdesk-1"
            }
        }

        print("Day 15 MCP Agent is ready.")

        while True:

            user_input = input("\nYou: ").strip()

            if user_input.lower() in ["exit", "quit"]:
                print("Exiting Day 15 MCP Agent.")
                break

            if not user_input:
                continue

            result = await graph.ainvoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": user_input
                        }
                    ],
                    "tool_steps": 0,
                    "max_tool_steps": 5,
                    "approved": False,
                    "trajectory": []
                },
                config=config
            )

            while "__interrupt__" in result:

                interrupts = result["__interrupt__"]

                for item in interrupts:
                    print("\nApproval required:")
                    print(item.value)

                decision = input(
                    "\nApprove this operation? (yes/no): "
                ).strip().lower()

                result = await graph.ainvoke(
                    Command(
                        resume={
                            "approved": decision == "yes"
                        }
                    ),
                    config=config
                )

            last_message = result["messages"][-1]

            if last_message.content:
                print("\nAgent:", last_message.content)


if __name__ == "__main__":
    asyncio.run(main())
