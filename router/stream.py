"""Forward every response byte and identify end-of-stream transport resets."""

import hashlib
import json


async def forward(content, output, data):
    digest = hashlib.sha256()
    done = finished = failed = False
    async for raw in content:
        # A failed data write, even one containing [DONE], is never a success.
        await output.write(raw)
        if raw.strip() == b"data: [DONE]":
            done = True
            continue
        try:
            chunk = json.loads(raw.removeprefix(b"data: "))
        except ValueError:
            continue
        if not isinstance(chunk, dict):
            continue
        if chunk.get("error"):
            failed = True
        if chunk.get("timings"):
            data["timings"] = chunk["timings"]
        if chunk.get("usage"):
            data["usage"] = chunk["usage"]
        if chunk.get("metrics"):
            data["speculation"] = chunk["metrics"].get("speculation")
        for choice in chunk.get("choices", []):
            finished |= choice.get("finish_reason") is not None
            delta = choice.get("delta") or choice.get("message") or {}
            digest.update((delta.get("content") or "").encode())
            for call in delta.get("tool_calls") or []:
                digest.update(
                    (call.get("function", {}).get("arguments") or "").encode()
                )
    try:
        await output.write_eof()
    except ConnectionResetError:
        # Pi may close after [DONE], before aiohttp writes the HTTP chunk
        # terminator. Retain the complete record for the native token audit.
        count = data.get("timings", {}).get("predicted_n")
        if not (
            done
            and finished
            and not failed
            and data["status"] == 200
            and count is not None
            and data.get("usage", {}).get("completion_tokens") == count
        ):
            raise
        data["closed_after_done"] = True
    data["text_args_sha256"] = digest.hexdigest()
