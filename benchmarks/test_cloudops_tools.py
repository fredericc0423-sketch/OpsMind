import asyncio

from app.cloudops_adapter import get_cloudops_adapter


async def main():

    client = get_cloudops_adapter()

    tools = await client.get_tools()

    print("Tool count:", len(tools))

    for tool in tools:

        print("\nTool name:", tool.name)

        print("Arguments:", tool.args)


if __name__ == "__main__":

    asyncio.run(main())