"""One Responses-API request the way opencode sends it: a tool, reasoning effort, streaming.

python3 tests/test_responses.py [base_url]  -> prints the event types, the tool call and usage.
"""

import json
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11434"
body = {
    "model": "qwen4-128k",
    "instructions": "You are a coding agent. Use tools when they help.",
    "input": [{"role": "user", "content": "List the files in the current directory."}],
    "tools": [{
        "type": "function", "name": "bash", "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                       "required": ["command"]},
    }],
    "reasoning": {"effort": "high"},
    "stream": True,
    "max_output_tokens": 400,
}
req = urllib.request.Request(BASE + "/v1/responses", json.dumps(body).encode(),
                             {"Content-Type": "application/json", "Accept": "text/event-stream"})
types: dict[str, int] = {}
final = None
with urllib.request.urlopen(req, timeout=600) as r:
    print("status", r.status)
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        types[ev.get("type", "?")] = types.get(ev.get("type", "?"), 0) + 1
        if ev.get("type") == "response.completed":
            final = ev["response"]
print("events", types)
if final:
    for item in final.get("output", []):
        if item.get("type") == "function_call":
            print("tool call", item.get("name"), item.get("arguments"))
        elif item.get("type") == "reasoning":
            print("reasoning item present")
        elif item.get("type") == "message":
            print("message", json.dumps(item.get("content"))[:200])
    print("usage", final.get("usage"))
else:
    print("no response.completed event")
