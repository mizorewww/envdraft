"""Launch unmodified host Pi with a temporary agent directory and loopback model."""

import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench.width_pair import engine
from router.bank import MODES


def ensure_free(port):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"端口 {port} 已使用。此入口需要单独运行。")


def swe340(env):
    """Select the measured, already built single-request runtime in this process."""
    splash = Path(
        env.get("ENVDRAFT_SPLASH32", "/tmp/research/swe340/repos/chain32")
    ).resolve()
    draft = Path(".local/stack-v19/draft").resolve()
    if not all(
        (draft / name).is_file() for name in ("config.json", "model.safetensors")
    ):
        raise SystemExit(
            "缺少 v19 草稿权重，请按 SWE340.md 准备 .local/stack-v19/draft。"
        )
    manifest = splash / "build/chain32.json"
    if (
        not os.access(splash / "build/splash", os.X_OK)
        or not (splash / "build/splash.metallib").is_file()
        or not manifest.is_file()
        or "metal/kernels/common/gguf_staged_tile.h"
        not in json.loads(manifest.read_text())
    ):
        raise SystemExit(
            "请按 SWE340.md 构建独立的 v131 运行时，并用 ENVDRAFT_SPLASH32 指向它。"
        )
    # An inherited experiment flag (even one set to "0") can select a
    # different Metal specialization. Only clear the child process settings.
    for key in list(env):
        if key.startswith("ENVDRAFT_") and key not in {
            "ENVDRAFT_MODE",
            "ENVDRAFT_WORKDIR",
            "ENVDRAFT_SEED",
            "ENVDRAFT_SPLASH32",
        }:
            del env[key]
    env.update(
        SPLASH=str(splash),
        ENVDRAFT_DRAFT=str(draft),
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
    return "toolwide"


def main():
    label = mode = os.getenv("ENVDRAFT_MODE", "stock")
    tuned = (
        "fusion-v5",
        "fusionfast-v5",
        "toolwide-v5",
        "budget-v5",
        "segments-v5",
        "ast-v5",
    )
    if mode == "swe340":
        mode = swe340(os.environ)
    if mode in tuned:
        draft = Path(
            os.getenv("ENVDRAFT_DRAFT", ".local/Qwen4-35B-A3B-DFlash2-v5")
        ).resolve()
        if not all(
            (draft / name).is_file() for name in ("config.json", "model.safetensors")
        ):
            raise SystemExit(
                "本机缺少 v5 草稿权重。请按 GOAL.md 设置 ENVDRAFT_DRAFT，或使用 ENVDRAFT_MODE=fusion。"
            )
        os.environ["ENVDRAFT_DRAFT"] = str(draft)
        mode = mode.removesuffix("-v5")
    if mode not in MODES and mode not in ("auto", "auto-heavy"):
        raise SystemExit(
            "可选模式 " + ", ".join([*MODES, "auto", "auto-heavy", "swe340", *tuned])
        )
    # Auto chooses the upstream engine profile. It uses unmodified proposals.
    profile, route = ("auto", "stock") if mode == "auto" else ("all", mode)
    if mode == "auto-heavy":
        profile, route = "auto", "heavy"
    for port in (18381, 18382):
        ensure_free(port)
    with tempfile.TemporaryDirectory(prefix="envdraft-pi-") as tmp:
        state = Path(tmp)
        tag = secrets.token_hex(10)
        os.environ["ENVDRAFT_STATE"] = tmp
        os.environ["PI_SKIP_VERSION_CHECK"] = "1"
        os.environ["PI_CODING_AGENT_DIR"] = str(state / "pi")
        (state / "pi").mkdir()
        config = {
            "providers": {
                "splash": {
                    "baseUrl": f"http://127.0.0.1:18382/{route}/{tag}/v1",
                    "api": "openai-completions",
                    "apiKey": "local-only",
                    "models": [
                        {
                            "id": "qwen4",
                            "name": "Qwen4 35B A3B (" + label + ")",
                            "reasoning": False,
                            "input": ["text"],
                            "contextWindow": 32768,
                            "maxTokens": 8192,
                        }
                    ],
                }
            }
        }
        (state / "pi/models.json").write_text(json.dumps(config))
        with engine(profile, state / "engine.log"):
            with (state / "gateway.log").open("w") as log:
                cmd = [sys.executable, "-m", "router.gateway"]
                if os.getenv("ENVDRAFT_SEED"):
                    cmd += ["--seed", os.environ["ENVDRAFT_SEED"]]
                gw = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                try:
                    for _ in range(100):
                        if gw.poll() is not None:
                            raise RuntimeError("本机网关启动失败")
                        with socket.socket() as sock:
                            if sock.connect_ex(("127.0.0.1", 18382)) == 0:
                                break
                        time.sleep(0.1)
                    else:
                        raise TimeoutError("本机网关启动超时")
                    pi = [
                        "pi",
                        "--provider",
                        "splash",
                        "--model",
                        "qwen4",
                        "--thinking",
                        "off",
                        "--no-extensions",
                        "--no-skills",
                        "--no-mcp",
                        "--no-prompt-templates",
                        "--no-context-files",
                        "--no-session",
                        *sys.argv[1:],
                    ]
                    return subprocess.call(pi, cwd=os.environ["ENVDRAFT_WORKDIR"])
                finally:
                    if gw.poll() is None:
                        gw.terminate()
                    gw.wait(timeout=20)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
