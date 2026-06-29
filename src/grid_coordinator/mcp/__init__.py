"""In-process MCP-style shared state + per-branch simulator sandboxes."""
from .state import MCPState, BranchSandbox
__all__ = ["MCPState", "BranchSandbox"]
