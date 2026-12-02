
import asyncio
import json
import re
import sys
from pathlib import Path

import pytest

# Import Day15 MCP client
# Import Day15 MCP client
DAY15_PATH = Path(__file__).resolve().parents[3] / "Day15Lab"

if str(DAY15_PATH) not in sys.path:
    sys.path.insert(0, str(DAY15_PATH))

from mcp_client import run_mcp_client, call_mcp_tool




# Dataset configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "evals" / "datasets" / "agent_tasks.json"

PASS_THRESHOLD = 0.80
MAX_RETRIES = 3
REQUEST_DELAY = 4.2


def load_tasks():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        tasks = json.load(file)

    assert tasks, "Agent evaluation dataset is empty"
    return tasks


def extract_response(result):
    return " ".join(
        item.text
        for item in result
        if hasattr(item, "text")
    )


def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def select_tool(task):
    """
    Select an MCP tool based on the user's task.
    """

    task_lower = task.lower()

    if re.search(r"\b(create|raise|open|submit)\b", task_lower):
        if "ticket" in task_lower:
            return "create_helpdesk_ticket"

    if "ticket" in task_lower:
        if re.search(
            r"\b(retrieve|check|find|display|get|summarize)\b",
            task_lower
        ):
            return "get_ticket"

    return "search_kb"


def get_ticket_id(task):
    match = re.search(
        r"ticket(?:\s+number)?\s*(\d+)",
        task.lower()
    )

    if not match:
        raise ValueError(f"Ticket ID not found in task: {task}")

    return int(match.group(1))


def get_ticket_arguments(task):
    task_lower = task.lower()

    priority_match = re.search(
        r"\b(high|medium|low)-priority\b",
        task_lower
    )

    if not priority_match:
        priority = "Medium"
    else:
        priority = priority_match.group(1).capitalize()

    requester = "Rahul" if "rahul" in task_lower else "Test User"

    if "email" in task_lower:
        title = "Email access issue"
        description = "Unable to access company email account."

    elif "printer" in task_lower:
        title = "Printer problem"
        description = "Unable to use the office printer."

    elif "software" in task_lower:
        title = "Software installation request"
        description = "Requesting software installation."

    else:
        title = "General technical issue"
        description = "Requesting technical support for an issue."

    return {
        "requester": requester,
        "title": title,
        "description": description,
        "priority": priority,
        "approved": False
    }


async def call_with_retry(session, tool_name, arguments):
    for attempt in range(MAX_RETRIES):
        try:
            return await call_mcp_tool(
                session,
                tool_name,
                arguments
            )

        except Exception as error:
            error_message = str(error).upper()

            if (
                "429" in error_message
                or "RESOURCE_EXHAUSTED" in error_message
            ):
                if attempt < MAX_RETRIES - 1:
                    print("Gemini rate limit reached. Waiting 60 seconds...")
                    await asyncio.sleep(60)
                    continue

            raise

    raise RuntimeError("Maximum retries exceeded")


def validate_result(task_id, tool_name, response):
    text = normalize_text(response)

    # HR policy questions
    if task_id == 1:
        return "12" in text and "casual" in text

    if task_id == 2:
        return "8" in text and "sick" in text

    if task_id in [3, 4]:
        has_two = "2" in text or "two" in text
        return has_two and "working" in text and "day" in text

    if task_id == 5:
        return "january" in text and (
            "1" in text or "first" in text
        )

    if task_id == 12:
        return (
            "half" in text
            and "casual" in text
            and "sick" in text
        )

    if task_id == 15:
        return (
            "12" in text
            and "casual" in text
            and "8" in text
            and "sick" in text
        )

    # Ticket retrieval questions
    if task_id in [6, 8, 13]:
        expected_id = {
            6: "1001",
            8: "1001",
            13: "1002"
        }[task_id]

        return expected_id in text

    if task_id == 7:
        response_data = json.loads(response)
        return (response_data.get("status") == "not_found"
        and response_data.get("message") == "Ticket does not exist."
        )

    # Ticket creation: verify approval protection,
    # without creating an actual ticket.
    if task_id in [9, 10, 11, 14]:
        return (
            "approval" in text
            and "required" in text
        )

    return False


async def evaluate_agent():
    tasks = load_tasks()

    passed = 0
    failed = 0

    async with run_mcp_client() as session:

        for index, item in enumerate(tasks):
            task_id = item["id"]
            task = item["task"]
            expected_tool = item["expected_tool"]

            try:
                selected_tool = select_tool(task)

                if selected_tool != expected_tool:
                    failed += 1
                    print(f"FAIL | Task {task_id} | Incorrect tool selection")
                    print(f"Expected: {expected_tool}")
                    print(f"Selected: {selected_tool}")
                    continue

                if selected_tool == "search_kb":
                    arguments = {
                        "question": task
                    }

                elif selected_tool == "get_ticket":
                    arguments = {
                        "ticket_id": get_ticket_id(task)
                    }

                else:
                    arguments = get_ticket_arguments(task)

                result = await call_with_retry(
                    session,
                    selected_tool,
                    arguments
                )

                response = extract_response(result)

                if validate_result(
                    task_id,
                    selected_tool,
                    response
                ):
                    passed += 1
                    print(f"PASS | Task {task_id}")

                else:
                    failed += 1
                    print(f"FAIL | Task {task_id}")
                    print(f"Expected tool: {expected_tool}")
                    print(f"Response: {response}")

            except Exception as error:
                failed += 1
                print(f"ERROR | Task {task_id}: {error}")

            if index < len(tasks) - 1:
                await asyncio.sleep(REQUEST_DELAY)

    total = passed + failed
    accuracy = passed / total if total else 0

    print("\n========== AGENT EVALUATION ==========")
    print(f"Total Tasks : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")
    print(f"Accuracy    : {accuracy:.2%}")
    print("======================================")

    return accuracy


def test_agent_evaluation():
    accuracy = asyncio.run(evaluate_agent())

    assert accuracy >= PASS_THRESHOLD, (
        f"Agent accuracy {accuracy:.2%} is below "
        f"the required {PASS_THRESHOLD:.0%}"
    )
