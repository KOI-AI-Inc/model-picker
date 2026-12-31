"""MCP server exposing the picker as tools. Run: model-picker-mcp --config model-picker.yaml"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Union


def build_server(config_path: Optional[str] = None):
    try:  # mcp 2.x
        from mcp.server.mcpserver import MCPServer as FastMCP
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP
        from mcp.server.fastmcp.exceptions import ToolError

    from .picker import ModelPicker
    from .types import ModelPickerError

    picker = ModelPicker.from_file(config_path)
    server = FastMCP("model-picker")

    @server.tool()
    def pick_model(
        goal: Optional[str] = None,
        task: Optional[str] = None,
        complexity: Union[int, float, str, None] = None,
        needs: Optional[list[str]] = None,
        input_tokens: Union[int, float, None] = None,
        output_tokens: Union[int, float, None] = None,
        min_quality: Union[int, float, None] = None,
    ) -> dict:
        """Pick the most cost-efficient allowed model that is good enough for the work.

        goal: what the agent is for overall. task: the specific step (optional).
        complexity: optional 1-5 or "low" / "medium" / "high", if you already know it.
        needs: required capabilities, any of "tools", "vision", "json".
        input_tokens / output_tokens: expected size of one call.
        min_quality: quality-tier floor, 1-5.
        Returns the model id to use, how to reach it, the reason, and fallbacks.
        """
        try:
            return picker.pick(
                goal, task, complexity=complexity, needs=needs,
                input_tokens=input_tokens, output_tokens=output_tokens, min_quality=min_quality,
            ).to_dict()
        except (ModelPickerError, ValueError) as e:
            raise ToolError(str(e)) from None

    @server.tool()
    def list_models() -> dict:
        """List the organization's allowed models with quality tiers and current prices."""
        return {"models": picker.list_models()}

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Model picker MCP server (stdio)")
    parser.add_argument("--config", help="Path to the allowed-models config (default: $MODEL_PICKER_CONFIG or ./model-picker.yaml)")
    args = parser.parse_args()
    from .types import ModelPickerError

    try:
        server = build_server(args.config)
    except ModelPickerError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
    except ImportError:
        print('error: the MCP server needs the "mcp" package: pip install "model-picker[mcp]"', file=sys.stderr)
        sys.exit(1)
    server.run()


if __name__ == "__main__":
    main()
