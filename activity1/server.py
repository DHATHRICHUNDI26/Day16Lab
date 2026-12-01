
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

print("Starting MCP server...", file=sys.stderr)

DAY12_PATH = Path(
    r"C:\Users\CCKR\OneDrive\Documents\Day12\day12Lab"
)

sys.path.insert(0, str(DAY12_PATH))

print("Importing RAG module...", file=sys.stderr)

from rag import retrieve

print("RAG module imported successfully.", file=sys.stderr)

mcp = FastMCP("HR Policy Search")


@mcp.tool()
def search_docs(query: str) -> list:
    """Search the HR leave policy and return relevant document chunks."""
    print(f"Searching documents: {query}", file=sys.stderr)
    return retrieve(query)


if __name__ == "__main__":
    print("Starting MCP communication...", file=sys.stderr)
    mcp.run()
