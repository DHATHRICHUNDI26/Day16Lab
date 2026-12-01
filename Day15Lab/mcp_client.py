
import os
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


BASE_DIR = Path(__file__).resolve().parent
SERVER_PATH = BASE_DIR / "mcp_server.py"

load_dotenv(BASE_DIR / ".env")

AUTH_TOKEN = os.getenv("MCP_AUTH_TOKEN", "")

if not AUTH_TOKEN:
    raise ValueError("MCP_AUTH_TOKEN is missing")


server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(SERVER_PATH)],
    env={
        **os.environ,
        "MCP_AUTH_TOKEN": AUTH_TOKEN,
        "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY", "")
    }
)

import os
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

SERVER_PATH = BASE_DIR / "mcp_server.py"

server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(SERVER_PATH)],
    env={
        **os.environ,
        "MCP_AUTH_TOKEN": os.getenv("MCP_AUTH_TOKEN", ""),
        "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY", "")
    }
)


@asynccontextmanager
async def run_mcp_client():

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:

            await session.initialize()

            yield session


async def call_mcp_tool(session, tool_name, arguments):

    result = await session.call_tool(
        tool_name,
        arguments={
            **arguments,
            "token": os.getenv("MCP_AUTH_TOKEN", "")
        }
    )

    if result.isError:
        raise RuntimeError(str(result.content))

    return result.content
@asynccontextmanager
async def run_mcp_client():

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            tools = await session.list_tools()

            print("Connected to MCP server")
            print("Available tools:")

            for tool in tools.tools:
                print("-", tool.name)

            yield session


async def call_mcp_tool(session, tool_name, arguments):

    result = await session.call_tool(
        tool_name,
        arguments={
            **arguments,
            "token": AUTH_TOKEN
        }
    )

    if result.isError:
        raise RuntimeError(str(result.content))

    return result.content


async def main():

    async with run_mcp_client() as session:

        result = await call_mcp_tool(
            session,
            "search_kb",
            {
                "question": "How many casual leaves are available per year?"
            }
        )

        print("\nKnowledge Base Result:")
        print(result)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
