"""Verify a real edit on a synthetic, in-memory read. Never execute the output."""

import json

from aiohttp import ClientSession

from router.gateway import ENDPOINT, ENGINE

FUNCTION = """def label_order(record):
    name = record.get("name", "").strip()
    if not name:
        name = "unknown"
    parts = [name]
    for key in ("region", "city", "district"):
        value = record.get(key, "").strip()
        if value:
            parts.append(value)
    separator = " - "
    label = separator.join(parts)
    if record.get("active"):
        return label
    return label.lower()"""


def tool(name, description, *fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {field: {"type": "string"} for field in fields},
                "required": list(fields),
            },
        },
    }


async def complete(body, mode, tag, *, stock=False):
    # Send identical chat JSON to both engines. Stock bypasses the candidate gateway.
    payload = {**body, "model": "qwen4", "temperature": 0, "cache_salt": tag}
    base = ENGINE if stock else ENDPOINT.removesuffix("/v1") + f"/{mode}/{tag}"
    url = base + "/v1/chat/completions"
    async with ClientSession() as client, client.post(url, json=payload) as resp:
        if resp.status != 200:
            raise RuntimeError(
                f"Splash HTTP {resp.status}: {(await resp.text())[:320]}"
            )
        return await resp.json()


async def warmup(*, stock=False):
    prompt = (
        "Return only the following Python source, unchanged.\n\n"
        "def score(xs):\n    total = 0\n    for x in xs:\n"
        "        if x > 0:\n            total += x\n    return total\n"
    )
    await complete(
        {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 100,
            "stream": False,
        },
        "stock",
        "warmup",
        stock=stock,
    )


def edit_request():
    source = FUNCTION + "\n"
    path = "labels.py"
    task = (
        "Use the file you just read. In label_order, change the final return from "
        "label.lower() to label.upper(). Call edit once with the complete function "
        "as oldText and the complete updated function as newText. Preserve every "
        "other character. Output only the tool call."
    )
    return {
        "messages": [
            {"role": "user", "content": f"Read {path} and tell me when you're ready."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_read",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": json.dumps({"path": path}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_read", "content": source},
            {"role": "assistant", "content": f"I've read {path} and I'm ready."},
            {"role": "user", "content": task},
        ],
        "tools": [
            tool("read", "Read the complete file.", "path"),
            tool(
                "edit",
                "Replace the unique exact occurrence of oldText in the file with newText.",
                "path",
                "oldText",
                "newText",
            ),
        ],
        "max_tokens": 768,
        "stream": False,
        "reasoning_effort": "none",
    }


def apply(choice):
    """Return the edited string or None. All model output is treated as data."""
    message = choice["message"]
    calls = message.get("tool_calls") or []
    if (
        choice["finish_reason"] != "tool_calls"
        or len(calls) != 1
        or (message.get("content") or "").strip()
    ):
        return None
    source = FUNCTION + "\n"
    try:
        call = calls[0]["function"]
        edit = json.loads(call["arguments"])
        if (
            call["name"] == "edit"
            and edit["path"] == "labels.py"
            and edit["oldText"].rstrip("\n") == FUNCTION
            and source.count(edit["oldText"]) == 1
        ):
            return source.replace(edit["oldText"], edit["newText"])
    except (TypeError, KeyError, ValueError, AttributeError):
        pass
    return None


async def smoke(turns, body):
    stock = turns is None
    await warmup(stock=stock)
    response = await complete(body, "toolwide", "smoke", stock=stock)
    if not stock:
        [record] = await turns("smoke")
        if record["timings"] != response["timings"]:
            raise RuntimeError("Splash and gateway timing records disagree")
    t = response["timings"]
    speed = 1000 * (t["predicted_n"] - 1) / t["predicted_ms"]
    choice = response["choices"][0]
    message = choice["message"]
    output = (
        choice["finish_reason"],
        message.get("content"),
        [call["function"] for call in message.get("tool_calls") or []],
    )
    result = apply(choice)
    passed = result == (FUNCTION + "\n").replace("label.lower()", "label.upper()")
    label = "Stock Splash + original DFlash2" if stock else "v131 + v19"
    print(
        f"{label}: {speed:.2f} tok/s, {t['predicted_n'] - 1} decoded, edit {'verified' if passed else 'failed'}",
        flush=True,
    )
    return output, result, passed
