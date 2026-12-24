"""Render a fixed, content-free reconstruction of paper turns with the pinned GLM tokenizer."""

import hashlib
import json
import random
import re
from pathlib import Path

from transformers import AutoTokenizer

t = AutoTokenizer.from_pretrained("glm", local_files_only=True)

rows = json.loads(Path("work/window.json").read_text())
dest = Path("prompts")
dest.mkdir(exist_ok=True)
words = sorted(w for w in t.get_vocab() if re.fullmatch("Ġ[a-z]{3,6}", w))
words = [
    " " + w[1:]
    for w in words
    if len(t.encode(" " + w[1:], add_special_tokens=False)) == 1
][:4096]


def chat(s):
    return t.apply_chat_template(
        [{"role": "user", "content": s}], add_generation_prompt=True, return_dict=False
    )


probe = chat(" apple")
front = probe.index(t.encode(" apple", add_special_tokens=False)[0])
overhead = len(probe) - 1
print(len(words), front, overhead)
assert len(words) > 500 and front >= 0
root = random.Random(0).choices(words, k=max(r["prompt"] for r in rows))
prefix = {}
needed = {r["predecessor"] for r in rows}
last = {r["predecessor"]: r["i"] for r in rows}
dig = hashlib.sha256()
with open(str(dest) + ".jsonl", "w") as log:
    for r in rows:
        i, p = r["i"], r["predecessor"]
        prev = prefix[p] if p >= 0 else root
        size = r["prompt"] - overhead
        k = max(0, min(r["reused"] - front, len(prev), size))
        data = prev[:k]
        rng = random.Random(f"0/{i}")
        if k < size and k < len(prev):
            word = rng.choice(words)
            while word == prev[k]:
                word = rng.choice(words)
            data.append(word)
        data += rng.choices(words, k=size - len(data))
        if p >= 0 and last[p] == i:
            del prefix[p]
        if i in needed:
            prefix[i] = data
        text = "".join(data)
        payload = text.encode()
        assert len(chat(text)) == r["prompt"], i
        (dest / f"{i}.txt").write_bytes(payload)
        dig.update(payload)
        print(
            json.dumps(
                {
                    "i": i,
                    "reconstructed_shared": k + front,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            ),
            file=log,
            flush=True,
        )
        if i % 100 == 0:
            print(i, flush=True)
Path(str(dest) + ".ready").write_text(dig.hexdigest())
