"""Run one copy of the patched Splash on loopback, with the v131 settings."""

import asyncio
import os
import signal
import socket
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout

from router.gateway import ENGINE, gateway

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
TARGET = LOCAL / "Qwen4-35B-A3B-4bit"
DRAFT = LOCAL / "stack-v19/draft"
STOCK_DRAFT = LOCAL / "Qwen4-35B-A3B-DFlash2"


def environment(state, measure, stock):
    env = {
        k: v
        for k, v in os.environ.items()
        if k in {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER"}
    }
    if stock:
        return env
    env.update(
        ENVDRAFT_BANK=str(state / "request.bin"),
        ENVDRAFT_WIDE="1",
        ENVDRAFT_REGISTER_INPUT="1",
        ENVDRAFT_ROUTE_SCORES="1",
        ENVDRAFT_GATE="1",
        ENVDRAFT_DIRECT16="1",
        ENVDRAFT_HISTORY="1",
        ENVDRAFT_REFRESH="128",
        ENVDRAFT_CHAIN32="64",
        ENVDRAFT_CONFIRMED="1",
        ENVDRAFT_LEAN_STAGE="1",
    )
    if measure:
        env.update(
            ENVDRAFT_STATS=str(state / "native.tsv"),
            ENVDRAFT_AUDIT=str(state / "audit"),
        )
    return env


async def ready(process):
    async with ClientSession(timeout=ClientTimeout(total=1)) as client:
        for _ in range(180):
            if process.returncode is not None:
                raise RuntimeError(f"Splash exited with status {process.returncode}")
            try:
                async with client.get(ENGINE + "/ready") as response:
                    if response.status == 200:
                        return
            except (ClientError, TimeoutError):
                pass
            await asyncio.sleep(1)
    raise RuntimeError("Splash did not become ready within the startup window")


@asynccontextmanager
async def serve(splash, *, measure, stock=False):
    for port in (18381, 18382):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))

    command = [
        str(splash / "splash"),
        "serve",
        "--model",
        "mlx-community/Qwen4-35B-A3B-4bit",
        "--model-dir",
        str(TARGET),
        "--draft-model",
        str(STOCK_DRAFT if stock else DRAFT),
        "--language-only",
        "--served-model-name",
        "qwen4",
        "--announce-served-name",
        "--host",
        "127.0.0.1",
        "--port",
        "18381",
        "--max-concurrent-requests",
        "1",
        "--max-context",
        "32768",
        "--max-cache-disk",
        "0",
        "--ple-memory",
        "off",
        "--verify-rows",
        "auto" if stock else "all",
        "--reasoning-effort",
        "none",
        "--sampling-default",
        "temperature=0",
    ]
    print("Starting stock Splash…" if stock else "Starting v131…", flush=True)
    with tempfile.TemporaryDirectory(dir=LOCAL) as folder:
        state = Path(folder)
        with (state / "engine.log").open("wb") as log:
            proc = await asyncio.create_subprocess_exec(
                *command,
                env=environment(state, measure, stock),
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        try:
            try:
                await ready(proc)
            except RuntimeError:
                print((state / "engine.log").read_text(errors="replace")[-1800:])
                raise
            if stock:
                yield state, None
                return
            async with gateway(
                state, TARGET / "tokenizer.json", measure=measure
            ) as turns:
                yield state, turns
        finally:
            if proc.returncode is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=15)
                except TimeoutError:
                    os.killpg(proc.pid, signal.SIGKILL)
                    await proc.wait()
