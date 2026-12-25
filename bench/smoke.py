"""Compare greedy responses for a single warmed prompt, force independent cache salts."""

import hashlib
import secrets
import sys

import httpx

tag = secrets.token_hex(5)
msg = [
    {
        "role": "user",
        "content": "Return only the following Python source, unchanged.\n\ndef score(xs):\n    total = 0\n    for x in xs:\n        if x > 0:\n            total += x\n    return total\n",
    }
]
for mode in sys.argv[1:] or ["stock", "ar", "stock", "learned"]:
    url = f"http://127.0.0.1:18382/{mode}/{tag}-{secrets.token_hex(2)}/v1/chat/completions"
    res = httpx.post(
        url, json={"messages": msg, "max_tokens": 100, "stream": False}, timeout=90
    )
    if res.status_code != 200:
        raise ValueError(res.text[:400])
    r = res.json()
    s = r["choices"][0]["message"]["content"]
    print(
        mode, hashlib.sha256(s.encode()).hexdigest()[:10], r.get("timings"), flush=True
    )
