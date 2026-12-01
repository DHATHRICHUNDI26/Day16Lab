
from memory.short_term import ShortTermMemory

memory = ShortTermMemory(max_turns=3)

memory.add_turn("Hello", "Hi!")
memory.add_turn("My name is Dhathri", "Nice to meet you!")
memory.add_turn("I use Windows", "Got it.")
memory.add_turn("I have a Wi-Fi issue", "Let's troubleshoot.")
memory.add_turn(
    "I prefer Python for programming",
    "I'll keep that in mind."
)

memory.add_turn(
    "I am learning AI agents",
    "That's great!"
)

memory.add_turn(
    "I use Gemini for my projects",
    "Understood."
)
print("Recent conversation:")
for turn in memory.get_recent_history():
    print(turn)

print("\nTotal stored turns:", len(memory.get_recent_history()))
print("\nRunning Summary:")
print(memory.get_summary())