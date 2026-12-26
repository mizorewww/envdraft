"""Local single-client OpenAI gateway. Do not expose the native engine or control files."""

import asyncio
import fcntl
import hashlib
import json
import os
import secrets
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import aiohttp
from aiohttp import web
from tokenizers import Tokenizer

from router import fusion
from router.bank import MODES, publish, views
from router.compiler import Compiler, proposals
from router.swe import dispatch, read_policy

ROOT = Path(os.environ.get("ENVDRAFT_STATE", ".local"))
BASE = "http://127.0.0.1:18381"
lock = asyncio.Lock()
tok = Tokenizer.from_file(".local/Qwen4-35B-A3B-4bit/tokenizer.json")


@asynccontextmanager
async def serialize():
    # A second process can serve a different sampling profile on another port.
    # The native adapter still has a single shared request.bin file.
    async with lock:
        with (ROOT / "gateway.lock").open("a") as guard:
            while True:
                try:
                    fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.02)
            yield


async def handle(request):
    mode = request.match_info["mode"]
    tag = request.match_info["tag"]
    if (
        mode not in MODES
        or not tag.isascii()
        or not tag.replace("-", "").isalnum()
        or len(tag) > 80
    ):
        raise web.HTTPBadRequest()
    body = await request.json()
    async with serialize(), AsyncExitStack() as tasks:
        start = time.perf_counter()
        seq = secrets.randbelow(2**31 - 1) + 1
        body.update(model="qwen4", temperature=0, cache_salt=tag)
        if request.app["seed"] is not None:
            body.update(temperature=1.0, top_k=20, top_p=0.95, seed=request.app["seed"])
        banks = []
        if mode in ("learned", "longer"):
            banks = [
                (k, tok.encode(s, add_special_tokens=False).ids)
                for k, s in views(body["messages"]) + list(proposals(body["messages"]))
            ]
        decision = None
        options = body.pop("_swe", {}) if os.getenv("ENVDRAFT_SWEEP") == "1" else {}
        if mode in fusion.MODES:
            decision = await tasks.enter_async_context(
                fusion.dispatch(
                    ROOT / "request.bin",
                    mode,
                    seq,
                    body,
                    tok,
                    request.app["compiler"],
                    request.app["policy"],
                    options.get("combo", "all"),
                    request.app["snapshot"],
                )
            )
            count = decision["bank_n"]
        elif mode == "swe":
            if os.getenv("ENVDRAFT_SWEEP") == "1" and (
                control := os.getenv("ENVDRAFT_CONTROL")
            ):
                options = dict(
                    force="substitute" if control == "substitute" else "compiler",
                    shadow=control == "shadow",
                    sync=control == "sync",
                )
            decision = await tasks.enter_async_context(
                dispatch(
                    ROOT / "request.bin",
                    seq,
                    body,
                    tok,
                    request.app["compiler"],
                    request.app["policy"],
                    options,
                )
            )
            count = decision["bank_n"]
        else:
            count = publish(ROOT / "request.bin", mode, seq, banks)
        prep = 1000 * (time.perf_counter() - start)
        data = {
            "seed": request.app["seed"],
            "id": seq,
            "mode": mode,
            "tag": tag,
            "bank_n": count,
            "prepare_ms": round(prep, 3),
        }
        if request.app["capture"]:
            (ROOT / "requests" / f"{seq}.json").write_text(json.dumps(body))
        async with request.app["client"].post(
            BASE + "/v1/chat/completions", json=body
        ) as resp:
            data["status"] = resp.status
            output = web.StreamResponse(
                status=resp.status,
                headers={"Content-Type": resp.headers["Content-Type"]},
            )
            await output.prepare(request)
            for_hash = hashlib.sha256()
            async for raw in resp.content:
                await output.write(raw)
                try:
                    chunk = json.loads(raw.removeprefix(b"data: "))
                except ValueError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("timings"):
                    data["timings"] = chunk["timings"]
                if chunk.get("usage"):
                    data["usage"] = chunk["usage"]
                if chunk.get("metrics"):
                    data["speculation"] = chunk["metrics"].get("speculation")
                for c in chunk.get("choices", []):
                    d = c.get("delta") or c.get("message") or {}
                    for_hash.update((d.get("content") or "").encode())
                    for tc in d.get("tool_calls") or []:
                        for_hash.update(
                            (tc.get("function", {}).get("arguments") or "").encode()
                        )
            await output.write_eof()
            data["elapsed_ms"] = round(1000 * (time.perf_counter() - start), 2)
            if decision:
                data["route"] = decision
                data["bank_n"] = decision["bank_n"]
            data["text_args_sha256"] = for_hash.hexdigest()
            if os.getenv("ENVDRAFT_TOKEN_DIGEST") == "1" and resp.status == 200:
                # Only for isolated, serial benchmarks, with lookahead intact.
                audit = Path(os.environ["ENVDRAFT_AUDIT"])
                for _ in range(100):
                    if audit.is_file():
                        lines = audit.read_bytes().splitlines()
                        if (
                            len(lines) == 2
                            and lines[0].split()[:1] == [str(seq).encode()]
                            and len(lines[1].split())
                            == data.get("timings", {}).get("predicted_n")
                        ):
                            data["tokens_sha256"] = hashlib.sha256(lines[1]).hexdigest()
                            # The native audit is replaced after each request.
                            # Preserve command timings before the next Pi turn.
                            data["command_ms"] = list(map(float, lines[0].split()[1:]))
                            break
                    await asyncio.sleep(0.001)
                else:
                    raise RuntimeError("token audit unavailable or inconsistent")
            with (ROOT / "requests.jsonl").open("a") as f:
                f.write(json.dumps(data) + "\n")
            return output


async def setup(app):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=950)) as c:
        app["client"] = c
        app["snapshot"] = fusion.snapshot(os.environ.get("ENVDRAFT_PROJECT_SNAPSHOT"))
        app["compiler"] = Compiler()
        app["policy"] = read_policy()
        try:
            yield
        finally:
            await app["compiler"].close()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--seed", type=int, help="Use Qwen generation config with controlled seed"
    )
    p.add_argument("--port", type=int, default=18382)
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    (ROOT / "requests").mkdir(exist_ok=True, mode=0o700)
    app = web.Application(client_max_size=2000000)
    app["capture"] = args.capture
    app["seed"] = args.seed
    app.cleanup_ctx.append(setup)
    app.router.add_post("/{mode}/{tag}/v1/chat/completions", handle)
    web.run_app(app, host="127.0.0.1", port=args.port)
