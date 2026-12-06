"""Shared MCP server instance for the Google Health MCP server."""

from importlib.metadata import version

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("google-health-mcp", version=version("google-health-mcp"))
