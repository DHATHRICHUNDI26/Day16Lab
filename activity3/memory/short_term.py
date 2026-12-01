
from collections import deque
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class ShortTermMemory:

    def __init__(self, max_turns=5):
        self.max_turns = max_turns
        self.conversation = deque()
        self.summary = ""

    def add_turn(self, user_message, assistant_message):
        self.conversation.append({
            "user": user_message,
            "assistant": assistant_message
        })

        if len(self.conversation) > self.max_turns:
            self.update_running_summary()
            self.conversation.popleft()

    def update_running_summary(self):
        oldest_turn = self.conversation[0]

        prompt = f"""
                You maintain a concise, cumulative conversation memory.

                Existing summary:
{self.summary}

Older conversation:
User: {oldest_turn['user']}
Assistant: {oldest_turn['assistant']}

Instructions:
- Preserve important user facts and preferences.
- Ignore greetings and unimportant small talk.
- Do not remove useful information from the existing summary.
- Add new information without repeating existing facts.
- Return only the updated summary.
"""

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        self.summary = response.text.strip()

    def get_recent_history(self):
        return list(self.conversation)

    def get_summary(self):
        return self.summary

    def get_context(self):
        return {
            "summary": self.summary,
            "recent_conversation": self.get_recent_history()
        }
