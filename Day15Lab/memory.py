
import os
from google import genai
from agent.graph import build_graph
from mcp_client import run_mcp_client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

from dotenv import load_dotenv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
MODEL = "gemini-3.5-flash-lite"

MAX_MESSAGES = 10


class ConversationMemory:

    def __init__(self):
        self.history = []
        self.summary = ""

    def add_message(self, role, content):
        self.history.append({
            "role": role,
            "content": content
        })

        if len(self.history) > MAX_MESSAGES:
            self.compact()

    def compact(self):
        old_messages = self.history[:-6]

        if not old_messages:
            return

        conversation = "\n".join(
            f"{m['role']}: {m['content']}"
            for m in old_messages
        )

        prompt = f"""
        Update this conversation summary.

        Previous summary:
        {self.summary}

        New conversation:
        {conversation}

        Preserve important facts, user preferences,
        ticket IDs and unresolved requests.
        Return only the updated summary.
        """

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )

        self.summary = response.text.strip()
        self.history = self.history[-6:]

    def get_context(self):
        return {
            "summary": self.summary,
            "recent_messages": self.history
        }
