from memory.long_term import LongTermMemory

memory = LongTermMemory()

query = "What operating system does the user use?"

results = memory.recall_facts(query)

print("Persistence Test")
print("Query:", query)
print("Retrieved facts:")

for fact in results:
    print("-", fact)