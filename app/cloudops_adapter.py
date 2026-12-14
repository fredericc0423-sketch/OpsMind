import os

from langchain_mcp_adapters.client import MultiServerMCPClient


def get_cloudops_adapter():

    url = os.getenv(
        "CLOUDOPS_MCP_URL",
        "http://127.0.0.1:18081/mcp"
    )

    return MultiServerMCPClient({
        "cloudops": {
            "url": url,
            "transport": "streamable_http"
        }
    })