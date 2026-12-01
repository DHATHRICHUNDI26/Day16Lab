import sys
from pathlib import Path

DAY12_PATH = Path(
    r"C:\Users\CCKR\OneDrive\Documents\Day12\day12Lab"
)

sys.path.insert(0, str(DAY12_PATH))

from rag import retrieve

print("RAG retriever imported successfully!")