"""External integrations for memBrain.

Contains agent-facing tool integrations that complement the core
Belief → Decision → Action consistency layer:

- ``cockroach_mcp`` — official CockroachDB Cloud Managed MCP server
  (read-only inspection capability).
"""

from membrain.integrations.cockroach_mcp import (
    CockroachMCPClient,
    McpConfigurationError,
    McpConnectionError,
    McpInspectionError,
    McpInspectionResult,
    McpReadOnlyViolationError,
    create_cockroach_mcp_client,
)

__all__ = [
    "CockroachMCPClient",
    "McpConfigurationError",
    "McpConnectionError",
    "McpInspectionError",
    "McpInspectionResult",
    "McpReadOnlyViolationError",
    "create_cockroach_mcp_client",
]
