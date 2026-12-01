
from memory.long_term import LongTermMemory

memory = LongTermMemory()

# Save important facts
memory.save_fact("My name is Dhathri.")
memory.save_fact("I use Windows 11.")
memory.save_fact("I prefer Python for programming.")
memory.save_fact("I am learning AI agents.")

print("Facts saved successfully!")

# Retrieve relevant facts
query = "Which operating system do I use?"

results = memory.recall_facts(query)

print("\nQuery:", query)
print("Retrieved facts:")

for fact in results:
    print("-", fact)
