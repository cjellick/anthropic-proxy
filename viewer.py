#!/usr/bin/env python3
"""
Web viewer for Anthropic API request/response logs.

Usage:
    uv run viewer.py

Then open http://localhost:5002 in your browser.
"""

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, send_from_directory, request

app = Flask(__name__)

LOG_DIR = Path(__file__).parent / "logs"


def parse_log_files():
    """Parse all log files and return structured data."""
    logs = []

    if not LOG_DIR.exists():
        return logs

    # Group request/response pairs by ID
    files = {}
    for f in LOG_DIR.glob("*.json"):
        match = re.match(r"(\d+)_(request|response)\.json", f.name)
        if match:
            req_id, file_type = match.groups()
            if req_id not in files:
                files[req_id] = {}
            files[req_id][file_type] = f

    # Build log entries
    for req_id, file_pair in files.items():
        entry = {
            "id": req_id,
            "timestamp": None,
            "provider": "anthropic",
            "model": None,
            "input_tokens": None,
            "output_tokens": None,
            "request": None,
            "response": None,
        }

        # Parse request
        if "request" in file_pair:
            try:
                with open(file_pair["request"]) as f:
                    data = json.load(f)
                    entry["request"] = data
                    entry["model"] = data.get("model", "unknown")
                    entry["provider"] = data.get("_provider", "anthropic")
                    # Convert timestamp from ID
                    try:
                        ts = int(req_id) / 1000
                        entry["timestamp"] = datetime.fromtimestamp(ts).isoformat()
                    except:
                        entry["timestamp"] = req_id
            except Exception as e:
                entry["request"] = {"error": str(e)}

        # Parse response
        if "response" in file_pair:
            try:
                with open(file_pair["response"]) as f:
                    data = json.load(f)
                    entry["response"] = data
                    usage = data.get("usage", {})
                    entry["input_tokens"] = (
                        usage.get("input_tokens")
                        or usage.get("prompt_tokens")
                    )
                    entry["output_tokens"] = (
                        usage.get("output_tokens")
                        or usage.get("completion_tokens")
                    )
            except Exception as e:
                entry["response"] = {"error": str(e)}

        logs.append(entry)

    # Sort by timestamp descending
    logs.sort(key=lambda x: x["id"], reverse=True)

    return logs


@app.route("/")
def index():
    return send_from_directory(".", "viewer.html")


@app.route("/api/logs")
def get_logs():
    logs = parse_log_files()
    return jsonify(logs)


@app.route("/api/log/<log_id>")
def get_log(log_id):
    logs = parse_log_files()
    for log in logs:
        if log["id"] == log_id:
            return jsonify(log)
    return jsonify({"error": "Not found"}), 404


@app.route("/api/logs/delete", methods=["POST"])
def delete_logs():
    """Delete log files by ID."""
    data = request.get_json()
    ids = data.get("ids", [])

    if not ids:
        return jsonify({"error": "No IDs provided"}), 400

    deleted = 0
    errors = []

    for log_id in ids:
        # Delete request file
        request_file = LOG_DIR / f"{log_id}_request.json"
        response_file = LOG_DIR / f"{log_id}_response.json"

        try:
            if request_file.exists():
                request_file.unlink()
                deleted += 1
            if response_file.exists():
                response_file.unlink()
        except Exception as e:
            errors.append(f"{log_id}: {str(e)}")

    if errors:
        return jsonify({"deleted": deleted, "errors": errors}), 207

    return jsonify({"deleted": deleted})


if __name__ == "__main__":
    print("=" * 60)
    print("  Log Viewer")
    print("=" * 60)
    print(f"\nOpen http://localhost:5002 in your browser")
    print(f"Reading logs from: {LOG_DIR}")
    print("\nPress Ctrl+C to stop\n")

    app.run(host="0.0.0.0", port=5002, debug=True)
