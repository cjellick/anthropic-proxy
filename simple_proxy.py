#!/usr/bin/env python3
"""
Simple HTTP proxy that logs Anthropic API requests/responses.

This proxy sits between your client and the Anthropic API, logging all
request and response content in a readable format.

Usage:
    uv run simple_proxy.py

Then configure your client to use http://localhost:5001 as the base URL.
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, request, Response
import requests

app = Flask(__name__)

# Configuration
ANTHROPIC_API_URL = "https://api.anthropic.com"
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Colors for terminal output
COLORS = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "blue": "\033[34m",
    "magenta": "\033[35m",
    "cyan": "\033[36m",
}


def colorize(text, color):
    return f"{COLORS.get(color, '')}{text}{COLORS['reset']}"


def format_messages(messages, indent=2):
    """Format messages for display."""
    lines = []
    prefix = " " * indent

    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")

        # Color by role
        role_colors = {
            "system": "yellow",
            "user": "green",
            "assistant": "cyan",
            "tool": "magenta",
        }
        role_color = role_colors.get(role, "reset")

        # Handle content types
        if isinstance(content, str):
            content_str = content
        elif isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(block.get("text", ""))
                    elif block.get("type") == "tool_use":
                        tool_name = block.get("name", "?")
                        tool_input = json.dumps(block.get("input", {}), indent=2)
                        parts.append(f"[TOOL_USE: {tool_name}]\n{tool_input}")
                    elif block.get("type") == "tool_result":
                        tool_id = block.get("tool_use_id", "?")
                        result = block.get("content", "")
                        if isinstance(result, list):
                            result = "\n".join(
                                p.get("text", str(p)) if isinstance(p, dict) else str(p)
                                for p in result
                            )
                        parts.append(f"[TOOL_RESULT: {tool_id}]\n{result}")
                    elif block.get("type") == "image":
                        parts.append("[IMAGE]")
                    else:
                        parts.append(f"[{block.get('type', '?')}]")
            content_str = "\n".join(parts)
        else:
            content_str = str(content)

        # Truncate very long content for display
        if len(content_str) > 2000:
            content_str = (
                content_str[:2000] + f"\n... [{len(content_str) - 2000} more chars]"
            )

        lines.append(
            f"{prefix}{colorize(f'[{role.upper()}]', role_color)} {content_str}"
        )

    return "\n".join(lines)


def format_response(response_json):
    """Format Anthropic response for display."""
    lines = []

    # Extract content blocks
    for block in response_json.get("content", []):
        if block.get("type") == "text":
            text = block.get("text", "")
            if len(text) > 2000:
                text = text[:2000] + f"\n... [{len(text) - 2000} more chars]"
            lines.append(f"  {colorize('[ASSISTANT]', 'cyan')} {text}")
        elif block.get("type") == "tool_use":
            tool_name = block.get("name", "?")
            tool_input = json.dumps(block.get("input", {}), indent=2)
            if len(tool_input) > 1000:
                tool_input = tool_input[:1000] + "\n... [truncated]"
            lines.append(
                f"  {colorize(f'[TOOL_USE: {tool_name}]', 'magenta')}\n{tool_input}"
            )

    return "\n".join(lines) if lines else "  (empty response)"


def log_request(req_id, method, path, headers, body):
    """Log a request to console and file."""
    timestamp = datetime.now().isoformat()

    print("\n" + "=" * 80)
    print(colorize(f"REQUEST {req_id}", "bold"))
    print(f"Time: {timestamp}")
    print(f"{method} {path}")

    if body:
        try:
            data = json.loads(body)
            model = data.get("model", "?")
            print(f"Model: {model}")

            messages = data.get("messages", [])
            if messages:
                print(colorize("\n--- Messages ---", "bold"))
                print(format_messages(messages))

            # Log to file
            log_file = LOG_DIR / f"{req_id}_request.json"
            with open(log_file, "w") as f:
                json.dump(data, f, indent=2)

        except json.JSONDecodeError:
            print(f"Body: {body[:500]}...")


def log_response(req_id, status_code, body):
    """Log a response to console and file."""
    print(colorize(f"\n--- Response (Status: {status_code}) ---", "bold"))

    if body:
        try:
            data = json.loads(body)

            # Usage info
            usage = data.get("usage", {})
            if usage:
                print(
                    f"Tokens: {usage.get('input_tokens', '?')} in / {usage.get('output_tokens', '?')} out"
                )

            print(format_response(data))

            # Log to file
            log_file = LOG_DIR / f"{req_id}_response.json"
            with open(log_file, "w") as f:
                json.dump(data, f, indent=2)

        except json.JSONDecodeError:
            print(f"Body: {body[:500]}...")

    print("=" * 80 + "\n")


def reconstruct_streaming_response(sse_data):
    """Reconstruct a complete response from SSE streaming events."""
    response = {
        "id": None,
        "type": "message",
        "role": "assistant",
        "content": [],
        "model": None,
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }

    current_content_block = None
    current_text = ""
    current_tool_input = ""

    for line in sse_data.split("\n"):
        if not line.startswith("data: "):
            continue

        try:
            data = json.loads(line[6:])
            event_type = data.get("type", "")

            if event_type == "message_start":
                msg = data.get("message", {})
                response["id"] = msg.get("id")
                response["model"] = msg.get("model")
                response["usage"]["input_tokens"] = msg.get("usage", {}).get(
                    "input_tokens", 0
                )

            elif event_type == "content_block_start":
                block = data.get("content_block", {})
                current_content_block = {
                    "type": block.get("type"),
                    "text": "" if block.get("type") == "text" else None,
                }
                if block.get("type") == "tool_use":
                    current_content_block["id"] = block.get("id")
                    current_content_block["name"] = block.get("name")
                    current_content_block["input"] = {}
                    current_tool_input = ""
                current_text = ""

            elif event_type == "content_block_delta":
                delta = data.get("delta", {})
                if delta.get("type") == "text_delta":
                    current_text += delta.get("text", "")
                elif delta.get("type") == "input_json_delta":
                    current_tool_input += delta.get("partial_json", "")

            elif event_type == "content_block_stop":
                if current_content_block:
                    if current_content_block["type"] == "text":
                        current_content_block["text"] = current_text
                    elif current_content_block["type"] == "tool_use":
                        try:
                            current_content_block["input"] = (
                                json.loads(current_tool_input)
                                if current_tool_input
                                else {}
                            )
                        except json.JSONDecodeError:
                            current_content_block["input"] = {
                                "_raw": current_tool_input
                            }
                    response["content"].append(current_content_block)
                current_content_block = None
                current_text = ""
                current_tool_input = ""

            elif event_type == "message_delta":
                delta = data.get("delta", {})
                response["stop_reason"] = delta.get("stop_reason")
                response["stop_sequence"] = delta.get("stop_sequence")
                usage = data.get("usage", {})
                response["usage"]["output_tokens"] = usage.get("output_tokens", 0)

            elif event_type == "message_stop":
                pass  # Message complete

        except json.JSONDecodeError:
            continue

    return response


@app.route("/<path:path>", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
def proxy(path):
    """Proxy all requests to Anthropic API."""
    req_id = f"{int(time.time() * 1000)}"

    # Get the request body
    body = request.get_data(as_text=True)

    # Log the request
    log_request(req_id, request.method, path, dict(request.headers), body)

    # Forward headers (excluding hop-by-hop headers)
    headers = {
        key: value
        for key, value in request.headers
        if key.lower() not in ["host", "content-length", "transfer-encoding"]
    }

    # Make request to Anthropic
    url = f"{ANTHROPIC_API_URL}/{path}"

    try:
        resp = requests.request(
            method=request.method,
            url=url,
            headers=headers,
            data=body,
            stream=True,
            timeout=300,
        )

        # Filter out hop-by-hop headers from response
        response_headers = {
            key: value
            for key, value in resp.headers.items()
            if key.lower() not in ["transfer-encoding", "connection", "keep-alive", "content-length"]
        }

        # For streaming responses, we need to handle differently
        if "text/event-stream" in resp.headers.get("content-type", ""):
            # Collect streaming response
            chunks = []

            def generate():
                for chunk in resp.iter_content(chunk_size=None):
                    chunks.append(chunk)
                    yield chunk

                # After streaming completes, reconstruct and log the full response
                try:
                    full_sse = b"".join(chunks).decode("utf-8")
                    reconstructed = reconstruct_streaming_response(full_sse)
                    log_response(req_id, resp.status_code, json.dumps(reconstructed))
                except Exception as e:
                    print(
                        colorize(f"Error reconstructing streaming response: {e}", "red")
                    )

            return Response(
                generate(),
                status=resp.status_code,
                headers=response_headers,
                content_type=resp.headers.get("content-type"),
            )
        else:
            # Non-streaming response
            response_body = resp.text
            log_response(req_id, resp.status_code, response_body)

            return Response(
                response_body,
                status=resp.status_code,
                headers=response_headers,
            )

    except Exception as e:
        print(colorize(f"ERROR: {e}", "red"))
        return Response(
            json.dumps({"error": str(e)}),
            status=500,
            content_type="application/json",
        )


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    print(colorize("=" * 60, "bold"))
    print(colorize("  Anthropic API Proxy", "bold"))
    print(colorize("=" * 60, "bold"))
    print(f"\nProxy URL:     http://localhost:5001")
    print(f"Forwarding to: {ANTHROPIC_API_URL}")
    print(f"Logs saved to: {LOG_DIR}")
    print("\nPoint your Anthropic client's base URL to http://localhost:5001")
    print("\nPress Ctrl+C to stop\n")

    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
