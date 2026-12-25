"""Render the single seeded asynchronous-task comparison from public numeric summaries."""

import csv
from html import escape
from pathlib import Path

root = Path("results")


def records(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


trials = {
    r["mode"]: r
    for r in records("terminal.csv")
    if r["task"] == "cancel-async-tasks" and r["run"] == "p2"
}
phases = records("phases.csv")
s = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 590" width="1280" height="590" role="img" aria-labelledby="title desc">',
    '<title id="title">单次异步任务的延迟分解</title>',
    '<desc id="desc">四次运行均通过六个测试。原版投机解码生成的 token 更多，压缩消耗额外时间。</desc>',
    '<style>text{font-family:Inter,-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}</style>',
]
ink = "#102F3A"
muted = "#496573"
colors = ["#116E75", "#8C589B", "#C36530", "#8A9FAA"]


def rect(x, y, w, h, color):
    s.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>')


def text(x, y, value, size=19, weight=500, color=ink, anchor="start"):
    s.append(
        f'<text x="{x:.2f}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'
    )


rect(0, 0, 1280, 590, "#F8FAFB")
text(43, 48, "同一题里，解码更快也可能耗时更长", 34, 750)
text(
    43,
    84,
    "Terminal-Bench 2.0   /   cancel-async-tasks     ·     Qwen4-35B-A3B 4-bit     ·     M3 Max     ·     四次均通过 6 项测试",
    19,
    500,
    muted,
)
for x, c, label in zip(
    [45, 323, 532, 826],
    colors,
    ["其余模型推理", "摘要请求", "摘要后首轮输入", "工具与其余开销"],
):
    rect(x, 116, 17, 17, c)
    text(x + 26, 131, label, 18, 550)
left = 218
scale = 0.917
for i in range(0, 901, 150):
    x = left + i * scale
    rect(x, 182, 1, 300, "#D6E1E4")
    text(x, 173, str(i), 16, 500, muted, "middle")
text(43, 173, "耗时（秒）", 17, 650, muted)
text(1140, 173, "解码 token/s", 17, 650, muted, "middle")
for i, (mode, title) in enumerate(
    [
        ("ar", "逐 token"),
        ("stock", "原版投机解码"),
        ("longer", "更长后缀规则"),
        ("learned", "学习路由"),
    ]
):
    r = trials[mode]
    assert r["passed"] == r["tests"] == "6"
    p = {x["phase"]: x for x in phases if x["trial"] == f"cancel-async-tasks-{mode}-p2"}

    def ms(key, col):
        return float(p.get(key, {}).get(col, 0)) / 1000

    first = (
        ms("ordinary", "decode_ms")
        + ms("ordinary", "prefill_ms")
        + ms("after_summary", "decode_ms")
    )
    second = ms("summary", "decode_ms") + ms("summary", "prefill_ms")
    third = ms("after_summary", "prefill_ms")
    secs = float(r["agent_s"])
    amounts = [first, second, third, secs - first - second - third]
    assert min(amounts) >= 0
    y = 204 + i * 73
    text(43, y + 17, title, 21, 660)
    text(43, y + 40, f"{int(r['output_tokens']):,} tokens", 16, 500, muted)
    x = left
    for amount, color in zip(amounts, colors):
        rect(x, y, amount * scale, 38, color)
        if amount * scale >= 105:
            text(
                x + amount * scale / 2,
                y + 26,
                f"{amount:.1f} s",
                17,
                640,
                "#FFFFFF",
                "middle",
            )
        x += amount * scale
    text(x + 10, y + 26, f"{secs:.2f} s", 18, 700)
    text(1140, y + 26, f"{float(r['decode_tps']):.1f}", 22, 680, ink, "middle")
rect(43, 496, 1186, 1, "#CFDDE2")
text(
    43,
    530,
    "原版投机解码执行了 22 次压缩。摘要请求与压缩后首轮输入合计 521 秒，占该次运行的 64%。",
    20,
    650,
)
text(
    43,
    563,
    "每组仅一次，seed 42。不同策略走出了不同的工具轨迹。色块表示观测到的耗时，不能直接推算改进策略能节省的时间。",
    17,
    500,
    muted,
)
s.append("</svg>")
(root / "latency.svg").write_text("\n".join(s) + "\n")
