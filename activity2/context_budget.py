
import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

CONTEXT_LIMIT = 8000
OUTPUT_RESERVE = 1500
SAFETY_MARGIN = 500

system_prompt = """
You are an HR policy assistant.
Answer questions using the provided HR policy documents.
Do not invent policy information.
If the answer is unavailable, say that you do not know.
"""

tool_schema = """
Tool: search_docs
Description: Search the HR leave policy.
Parameter:
- query: string
Returns relevant document chunks.
"""

retrieved_chunks = """
Up to 5 days of unused casual leave can be carried
over to the next year. Carried-over days must be
used by 31 March, or they lapse.

Sick leave cannot be carried over.
"""

conversation_history = """
User: How many casual leave days are available?
Assistant: Employees receive 12 casual leave days annually.
User: Can unused casual leave be carried forward?
"""

components = {
    "System Prompt": system_prompt,
    "Tool Schema": tool_schema,
    "Retrieved Chunks": retrieved_chunks,
    "Conversation History": conversation_history
}

def count_tokens(text):
    return len(encoding.encode(text))

total_tokens = 0

print("\nCONTEXT BUDGET REPORT")
print("-" * 40)

for name, content in components.items():
    tokens = count_tokens(content)
    total_tokens += tokens

    print(f"{name}: {tokens} tokens")

available_budget = (
    CONTEXT_LIMIT - OUTPUT_RESERVE - SAFETY_MARGIN
)

print("-" * 40)
print(f"Total context used: {total_tokens}")
print(f"Available input budget: {available_budget}")

if total_tokens <= available_budget:
    print("Status: Within context budget")
else:
    print("Status: Context budget exceeded")
