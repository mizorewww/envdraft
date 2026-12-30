"""Serialize one local Splash instance and prepare its speculative candidates."""

import asyncio
import secrets
from contextlib import asynccontextmanager

from aiohttp import ClientSession, ClientTimeout, web
from tokenizers import Tokenizer

from router.candidates import dispatch
from router.stream import forward

ENGINE = "http://127.0.0.1:18381"
ENDPOINT = "http://127.0.0.1:18382/v1"


async def audit_turn(path, seq, count):
    # Splash replaces this file after each turn. Check the token count and
    # retain the command timings only, before the next request takes the lock.
    for _ in range(100):
        if path.is_file():
            lines = path.read_bytes().splitlines()
            if (
                len(lines) == 2
                and lines[0].split()[:1] == [str(seq).encode()]
                and len(lines[1].split()) == count
            ):
                return list(map(float, lines[0].split()[1:]))
        await asyncio.sleep(0.001)
    raise RuntimeError("Missing or inconsistent Splash token audit")


@asynccontextmanager
async def gateway(state, tokenizer, *, measure):
    tok = Tokenizer.from_file(str(tokenizer))
    lock = asyncio.Lock()
    records = []

    async def chat(request):
        mode = request.match_info.get("mode", "toolwide")
        tag = request.match_info.get("tag", "local")
        body = await request.json()
        body.update(model="qwen4", temperature=0, cache_salt=tag)
        seq = secrets.randbelow(2**31 - 1) + 1

        # Every turn uses a unique sequence ID, but there is a single
        # request.bin shared with Splash. Hold the lock through the audit.
        async with (
            lock,
            dispatch(state / "request.bin", mode, seq, body, tok),
            client.post(ENGINE + "/v1/chat/completions", json=body) as resp,
        ):
            row = {"id": seq, "tag": tag, "status": resp.status, "mode": mode}
            output = web.StreamResponse(
                status=resp.status,
                headers={"Content-Type": resp.headers["Content-Type"]},
            )
            try:
                await output.prepare(request)
                await forward(resp.content, output, row)
            except ConnectionResetError:
                # The Pi time limit can close the client mid-turn. Cancel
                # without creating a partial measurement or an HTTP 500.
                raise asyncio.CancelledError from None
            if measure and mode != "stock" and resp.status == 200:
                row["command_ms"] = await audit_turn(
                    state / "audit", seq, row["timings"]["predicted_n"]
                )
                records.append(row)
            return output

    async def models(request):
        async with client.get(ENGINE + "/v1/models") as response:
            return web.Response(
                status=response.status,
                body=await response.read(),
                content_type="application/json",
            )

    async def turns(tag):
        async with lock:
            return [item for item in records if item["tag"] == tag]

    async with ClientSession(timeout=ClientTimeout(total=950)) as client:
        app = web.Application(client_max_size=2_000_000)
        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/chat/completions", chat)
        app.router.add_post(
            "/{mode:stock|toolwide}/{tag:[a-zA-Z0-9-]+}/v1/chat/completions", chat
        )
        runner = web.AppRunner(app, access_log=None, shutdown_timeout=1)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 18382).start()
            yield turns
        finally:
            await runner.cleanup()
