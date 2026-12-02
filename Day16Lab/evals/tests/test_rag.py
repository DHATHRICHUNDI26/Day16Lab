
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


# Dataset location
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "evals" / "datasets" / "rag_questions.json"

PASS_THRESHOLD = 0.80
REQUEST_DELAY = 4.2
MAX_RETRIES = 3


def load_questions():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        questions = json.load(file)

    assert questions, "RAG evaluation dataset is empty"
    return questions


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\bleaves\b", "leave", text)
    text = re.sub(r"\bcl\b", "casual leave", text)
    text = re.sub(r"\bsl\b", "sick leave", text)
    return " ".join(text.split())


def extract_response(result):
    return " ".join(
        item.text
        for item in result
        if hasattr(item, "text")
    )


def matches_expected(expected, answer):
    expected_text = normalize_text(expected)
    actual_text = normalize_text(answer)

    expected_words = set(expected_text.split())
    actual_words = set(actual_text.split())

    return expected_words.issubset(actual_words)


async def call_with_retry(session, question):
    for attempt in range(MAX_RETRIES):
        try:
            return await call_mcp_tool(
                session,
                "search_kb",
                {"question": question}
            )

        except Exception as error:
            error_message = str(error).upper()

            if (
                "429" in error_message
                or "RESOURCE_EXHAUSTED" in error_message
            ):
                if attempt < MAX_RETRIES - 1:
                    wait_time = 60
                    print(
                        f"Rate limit reached. "
                        f"Retrying in {wait_time} seconds..."
                    )
                    await asyncio.sleep(wait_time)
                    continue

            raise

    raise RuntimeError("Maximum retries exceeded")


async def evaluate_rag():
    questions = load_questions()

    passed = 0
    failed = 0

    async with run_mcp_client() as session:

        for index, item in enumerate(questions):
            question_id = item["id"]
            question = item["question"]
            expected = item["expected"]

            try:
                result = await call_with_retry(session, question)
                answer = extract_response(result)

                if matches_expected(expected, answer):
                    passed += 1
                    print(f"PASS | Question {question_id}")

                else:
                    failed += 1
                    print(f"FAIL | Question {question_id}")
                    print(f"Expected: {expected}")
                    print(f"Actual: {answer}")

            except Exception as error:
                failed += 1
                print(f"ERROR | Question {question_id}: {error}")

            # Keep requests within the free-tier rate limit.
            if index < len(questions) - 1:
                await asyncio.sleep(REQUEST_DELAY)

    total = passed + failed
    accuracy = passed / total if total else 0

    print("\n========== RAG EVALUATION ==========")
    print(f"Total Questions : {total}")
    print(f"Passed          : {passed}")
    print(f"Failed          : {failed}")
    print(f"Accuracy        : {accuracy:.2%}")
    print("===================================")

    return accuracy


def test_rag_evaluation():
    accuracy = asyncio.run(evaluate_rag())

    assert accuracy >= PASS_THRESHOLD, (
        f"RAG accuracy {accuracy:.2%} is below "
        f"the required {PASS_THRESHOLD:.0%}"
    )
