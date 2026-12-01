import asyncio
from mcp_client import run_mcp_client


async def main():
    async with run_mcp_client() as session:

        result = await session.list_tools()

        for tool in result.tools:
            print(f"\nTool: {tool.name}")
            print("Description:", tool.description)
            print("Input schema:", tool.inputSchema)


if __name__ == "__main__":
    asyncio.run(main())