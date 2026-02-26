#!/usr/bin/env python3
"""
Simple HTTP proxy that logs Anthropic and OpenAI API requests/responses.

This proxy sits between your client and the API, logging all
request and response content in a readable format.

Routing:
    /v1/messages          -> https://api.anthropic.com (Anthropic)
    /v1/chat/completions  -> https://api.openai.com   (OpenAI)
    /v1/responses         -> https://api.openai.com   (OpenAI)
    All other paths       -> https://api.anthropic.com (default)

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
OPENAI_API_URL = "https://api.openai.com"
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


def detect_provider(path):
    """Determine the upstream provider and URL based on the request path."""
    openai_prefixes = ("v1/chat/completions", "v1/responses")
    for prefix in openai_prefixes:
        if path == prefix or path.startswith(prefix + "/") or path.startswith(prefix + "?"):
            return "openai", OPENAI_API_URL
    return "anthropic", ANTHROPIC_API_URL


# ---------------------------------------------------------------------------
# Anthropic console formatters
# ---------------------------------------------------------------------------

def format_messages(messages, indent=2):
    """Format Anthropic messages for display."""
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


# ---------------------------------------------------------------------------
# OpenAI console formatters
# ---------------------------------------------------------------------------

def format_openai_messages(messages, indent=2):
    """Format OpenAI Chat Completions messages for display."""
    lines = []
    prefix = " " * indent

    role_colors = {
        "system": "yellow",
        "developer": "yellow",
        "user": "green",
        "assistant": "cyan",
        "tool": "magenta",
        "function": "magenta",
    }

    for msg in messages:
        role = msg.get("role", "unknown")
        role_color = role_colors.get(role, "reset")
        content = msg.get("content", "")

        if isinstance(content, str) and content:
            text = content
            if len(text) > 2000:
                text = text[:2000] + f"\n... [{len(text) - 2000} more chars]"
            lines.append(f"{prefix}{colorize(f'[{role.upper()}]', role_color)} {text}")
        elif isinstance(content, list):
            # Multi-part content (vision, etc.)
            parts = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        parts.append(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        parts.append("[IMAGE]")
                    else:
                        parts.append(f"[{part.get('type', '?')}]")
            text = "\n".join(parts)
            if len(text) > 2000:
                text = text[:2000] + f"\n... [{len(text) - 2000} more chars]"
            lines.append(f"{prefix}{colorize(f'[{role.upper()}]', role_color)} {text}")
        elif content is None and msg.get("tool_calls"):
            # Assistant message with tool calls only
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                name = fn.get("name", "?")
                args = fn.get("arguments", "")
                if len(args) > 500:
                    args = args[:500] + "... [truncated]"
                lines.append(f"{prefix}{colorize(f'[{role.upper()} TOOL_CALL: {name}]', 'magenta')} {args}")
        else:
            if content:
                lines.append(f"{prefix}{colorize(f'[{role.upper()}]', role_color)} {str(content)[:200]}")

    return "\n".join(lines)


def format_openai_responses_input(input_items, indent=2):
    """Format OpenAI Responses API input for display."""
    lines = []
    prefix = " " * indent

    for item in input_items:
        item_type = item.get("type", "unknown")

        if item_type == "message":
            role = item.get("role", "unknown")
            content = item.get("content", "")
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") in ("input_text", "text"):
                            parts.append(part.get("text", ""))
                        else:
                            parts.append(f"[{part.get('type', '?')}]")
                text = "\n".join(parts)
            else:
                text = str(content)
            if len(text) > 2000:
                text = text[:2000] + f"\n... [{len(text) - 2000} more chars]"
            role_colors = {"user": "green", "assistant": "cyan", "system": "yellow", "developer": "yellow"}
            role_color = role_colors.get(role, "reset")
            lines.append(f"{prefix}{colorize(f'[{role.upper()}]', role_color)} {text}")
        elif item_type == "function_call_output":
            call_id = item.get("call_id", "?")
            output = item.get("output", "")
            if len(output) > 500:
                output = output[:500] + "... [truncated]"
            lines.append(f"{prefix}{colorize(f'[FUNCTION_RESULT: {call_id}]', 'magenta')} {output}")
        else:
            lines.append(f"{prefix}[{item_type}] {json.dumps(item)[:200]}")

    return "\n".join(lines)


def format_openai_response(response_json):
    """Format OpenAI response for console display."""
    lines = []

    # Chat Completions format
    choices = response_json.get("choices", [])
    if choices:
        for choice in choices:
            msg = choice.get("message", {})
            content = msg.get("content", "")
            if content:
                if len(content) > 2000:
                    content = content[:2000] + f"\n... [{len(content) - 2000} more chars]"
                lines.append(f"  {colorize('[ASSISTANT]', 'cyan')} {content}")
            for tc in msg.get("tool_calls", []):
                fn = tc.get("function", {})
                name = fn.get("name", "?")
                args = fn.get("arguments", "")
                if len(args) > 1000:
                    args = args[:1000] + "\n... [truncated]"
                lines.append(f"  {colorize(f'[TOOL_CALL: {name}]', 'magenta')}\n{args}")
        return "\n".join(lines) if lines else "  (empty response)"

    # Responses API format
    output = response_json.get("output", [])
    if output:
        for item in output:
            item_type = item.get("type", "")
            if item_type == "message":
                for part in item.get("content", []):
                    if part.get("type") == "output_text":
                        text = part.get("text", "")
                        if len(text) > 2000:
                            text = text[:2000] + f"\n... [{len(text) - 2000} more chars]"
                        lines.append(f"  {colorize('[ASSISTANT]', 'cyan')} {text}")
            elif item_type == "function_call":
                name = item.get("name", "?")
                args = item.get("arguments", "")
                if len(args) > 1000:
                    args = args[:1000] + "\n... [truncated]"
                lines.append(f"  {colorize(f'[FUNCTION_CALL: {name}]', 'magenta')}\n{args}")
        return "\n".join(lines) if lines else "  (empty response)"

    return "\n".join(lines) if lines else "  (empty response)"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log_request(req_id, method, path, headers, body, provider="anthropic"):
    """Log a request to console and file."""
    timestamp = datetime.now().isoformat()

    print("\n" + "=" * 80)
    print(colorize(f"REQUEST {req_id} [{provider.upper()}]", "bold"))
    print(f"Time: {timestamp}")
    print(f"{method} {path}")

    if body:
        try:
            data = json.loads(body)
            model = data.get("model", "?")
            print(f"Model: {model}")

            if provider == "openai":
                # Chat Completions
                messages = data.get("messages", [])
                if messages:
                    print(colorize("\n--- Messages ---", "bold"))
                    print(format_openai_messages(messages))
                # Responses API
                input_items = data.get("input", [])
                if isinstance(input_items, list) and input_items:
                    print(colorize("\n--- Input ---", "bold"))
                    print(format_openai_responses_input(input_items))
                elif isinstance(input_items, str) and input_items:
                    print(colorize("\n--- Input ---", "bold"))
                    text = input_items
                    if len(text) > 2000:
                        text = text[:2000] + f"\n... [{len(text) - 2000} more chars]"
                    print(f"  {text}")
                instructions = data.get("instructions")
                if instructions:
                    print(colorize("\n--- Instructions ---", "bold"))
                    text = instructions
                    if len(text) > 2000:
                        text = text[:2000] + f"\n... [{len(text) - 2000} more chars]"
                    print(f"  {text}")
            else:
                messages = data.get("messages", [])
                if messages:
                    print(colorize("\n--- Messages ---", "bold"))
                    print(format_messages(messages))

            # Log to file with provider tag
            data["_provider"] = provider
            log_file = LOG_DIR / f"{req_id}_request.json"
            with open(log_file, "w") as f:
                json.dump(data, f, indent=2)

        except json.JSONDecodeError:
            print(f"Body: {body[:500]}...")


def log_response(req_id, status_code, body, provider="anthropic"):
    """Log a response to console and file."""
    print(colorize(f"\n--- Response (Status: {status_code}) ---", "bold"))

    if body:
        try:
            data = json.loads(body)

            # Usage info — handle both Anthropic and OpenAI field names
            usage = data.get("usage", {})
            if usage:
                input_tok = usage.get("input_tokens") or usage.get("prompt_tokens", "?")
                output_tok = usage.get("output_tokens") or usage.get("completion_tokens", "?")
                print(f"Tokens: {input_tok} in / {output_tok} out")

            if provider == "openai":
                print(format_openai_response(data))
            else:
                print(format_response(data))

            # Log to file with provider tag
            data["_provider"] = provider
            log_file = LOG_DIR / f"{req_id}_response.json"
            with open(log_file, "w") as f:
                json.dump(data, f, indent=2)

        except json.JSONDecodeError:
            print(f"Body: {body[:500]}...")

    print("=" * 80 + "\n")


# ---------------------------------------------------------------------------
# Streaming reconstruction
# ---------------------------------------------------------------------------

def reconstruct_streaming_response(sse_data):
    """Reconstruct a complete Anthropic response from SSE streaming events."""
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


def reconstruct_openai_chat_streaming(sse_data):
    """Reconstruct a complete OpenAI Chat Completions response from SSE events."""
    response = {
        "id": None,
        "object": "chat.completion",
        "model": None,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "",
            },
            "finish_reason": None,
        }],
        "usage": None,
    }

    content_parts = []
    tool_calls = {}  # index -> {id, type, function: {name, arguments}}

    for line in sse_data.split("\n"):
        line = line.strip()
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            break

        try:
            data = json.loads(payload)

            if response["id"] is None and data.get("id"):
                response["id"] = data["id"]
            if response["model"] is None and data.get("model"):
                response["model"] = data["model"]

            # Extract usage if present (some models send it in the final chunk)
            if data.get("usage"):
                response["usage"] = data["usage"]

            for choice in data.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("tool_calls"):
                    for tc in delta["tool_calls"]:
                        idx = tc.get("index", 0)
                        if idx not in tool_calls:
                            tool_calls[idx] = {
                                "id": tc.get("id", ""),
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        if tc.get("id"):
                            tool_calls[idx]["id"] = tc["id"]
                        fn = tc.get("function", {})
                        if fn.get("name"):
                            tool_calls[idx]["function"]["name"] = fn["name"]
                        if fn.get("arguments"):
                            tool_calls[idx]["function"]["arguments"] += fn["arguments"]
                finish = choice.get("finish_reason")
                if finish:
                    response["choices"][0]["finish_reason"] = finish

        except json.JSONDecodeError:
            continue

    response["choices"][0]["message"]["content"] = "".join(content_parts) or None
    if tool_calls:
        response["choices"][0]["message"]["tool_calls"] = [
            tool_calls[i] for i in sorted(tool_calls.keys())
        ]

    return response


def reconstruct_openai_responses_streaming(sse_data):
    """Reconstruct an OpenAI Responses API response from SSE events.

    The `response.completed` event contains the full final response object,
    so we prefer that. Fallback: accumulate output_text.delta events.
    """
    completed_response = None
    accumulated_text = []
    response_id = None
    model = None

    current_event_type = None

    for line in sse_data.split("\n"):
        line = line.strip()

        # Track named event types
        if line.startswith("event: "):
            current_event_type = line[7:].strip()
            continue

        if not line.startswith("data: "):
            if line == "":
                current_event_type = None
            continue

        payload = line[6:].strip()
        if payload == "[DONE]":
            break

        try:
            data = json.loads(payload)

            if current_event_type == "response.completed":
                # This event contains the full response object
                resp = data.get("response", data)
                if resp.get("object") == "response" or resp.get("output"):
                    completed_response = resp

            elif current_event_type == "response.created":
                resp = data.get("response", data)
                response_id = resp.get("id", response_id)
                model = resp.get("model", model)

            elif current_event_type == "response.output_text.delta":
                delta_text = data.get("delta", "")
                if delta_text:
                    accumulated_text.append(delta_text)

        except json.JSONDecodeError:
            continue

    if completed_response:
        return completed_response

    # Fallback: build a minimal response from accumulated deltas
    return {
        "id": response_id,
        "object": "response",
        "model": model,
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": "".join(accumulated_text),
            }],
        }] if accumulated_text else [],
    }


def reconstruct_streaming_response_for_provider(sse_data, provider, path):
    """Dispatch to the right streaming reconstruction function."""
    if provider == "openai":
        if "responses" in path:
            return reconstruct_openai_responses_streaming(sse_data)
        else:
            return reconstruct_openai_chat_streaming(sse_data)
    return reconstruct_streaming_response(sse_data)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/<path:path>", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
def proxy(path):
    """Proxy all requests to the appropriate upstream API."""
    req_id = f"{int(time.time() * 1000)}"

    # Determine upstream provider
    provider, upstream_url = detect_provider(path)

    # Get the request body
    body = request.get_data(as_text=True)

    # Log the request
    log_request(req_id, request.method, path, dict(request.headers), body, provider)

    # Forward headers (excluding hop-by-hop headers)
    headers = {
        key: value
        for key, value in request.headers
        if key.lower() not in ["host", "content-length", "transfer-encoding"]
    }

    # Make request to upstream
    url = f"{upstream_url}/{path}"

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
            if key.lower() not in ["transfer-encoding", "connection", "keep-alive", "content-length", "content-encoding"]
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
                    reconstructed = reconstruct_streaming_response_for_provider(
                        full_sse, provider, path
                    )
                    log_response(req_id, resp.status_code, json.dumps(reconstructed), provider)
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
            log_response(req_id, resp.status_code, response_body, provider)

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
    print(colorize("  API Proxy (Anthropic + OpenAI)", "bold"))
    print(colorize("=" * 60, "bold"))
    print(f"\nProxy URL:     http://localhost:5001")
    print(f"Logs saved to: {LOG_DIR}")
    print(colorize("\nRouting:", "bold"))
    print(f"  /v1/messages          -> {ANTHROPIC_API_URL}  (Anthropic)")
    print(f"  /v1/chat/completions  -> {OPENAI_API_URL}   (OpenAI)")
    print(f"  /v1/responses         -> {OPENAI_API_URL}   (OpenAI)")
    print(f"  /*                    -> {ANTHROPIC_API_URL}  (default)")
    print("\nPoint your API client's base URL to http://localhost:5001")
    print("\nPress Ctrl+C to stop\n")

    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
