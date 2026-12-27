"""German chat data for `chat-tune` (instruction fine-tuning of Qwen3 in the engine).

Usage: python3 build_german_chat_data.py <raw dir> <out dir>

Raw files (Hugging Face datasets, downloaded beforehand):
  oasst_de.json      mayflowergmbh/oasst_de       (OpenAssistant OASST-DE, Apache 2.0)    open questions
  dolly_de.json      mayflowergmbh/dolly-15k_de   (Dolly 15k German, CC BY-SA 3.0)        instructions, texts
  germanrag.jsonl    DiscoResearch/germanrag      (CC BY 4.0)                             answers from texts
  wmt_val.parquet    wmt/wmt19 de-en validation   (news test sets)                         translation
Correction examples are synthetic: German sentences from the answers above with inserted typical errors
(lower-case nouns, das/dass, seit/seid, wieder/wider, missing commas, swapped or doubled letters, haben/sein).

Writes train.jsonl / test.jsonl with {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}.
"""

import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
rng = random.Random(7)


def chat(user, assistant):
    return {"messages": [{"role": "user", "content": user.strip()}, {"role": "assistant", "content": assistant.strip()}]}


def instruction(e):
    text = e["instruction"].strip()
    if e.get("input", "").strip():
        text += "\n\n" + e["input"].strip()
    return chat(text, e["output"])


examples = {}
oasst = json.load(open(raw / "oasst_de.json"))
examples["oasst"] = [instruction(e) for e in oasst if e["output"].strip()]
dolly = [e for e in json.load(open(raw / "dolly_de.json")) if e["output"].strip()]
with_text = [e for e in dolly if e.get("input", "").strip()]
without = [e for e in dolly if not e.get("input", "").strip()]
rng.shuffle(without)
examples["dolly"] = [instruction(e) for e in with_text + without[:3000]]

rag_prompts = [
    "Beantworte die Frage nur anhand der folgenden Texte. Wenn die Texte die Antwort nicht enthalten, sage das.\n\n{ctx}\n\nFrage: {q}",
    "Lies die Texte und beantworte dann die Frage.\n\n{ctx}\n\nFrage: {q}",
]
rag = []
for line in open(raw / "germanrag.jsonl"):
    e = json.loads(line)
    ctx = "\n\n".join(f"Text {i + 1}:\n{c.strip()}" for i, c in enumerate(e["contexts"]))
    rag.append(chat(rng.choice(rag_prompts).format(ctx=ctx, q=e["question"].strip()), e["answer"]))
examples["rag"] = rag

pairs = [r["translation"] for r in pd.read_parquet(raw / "wmt_val.parquet").to_dict("records")]
rng.shuffle(pairs)
to_de = ["Übersetze ins Deutsche: {t}", "Übersetze den folgenden Text ins Deutsche:\n\n{t}", "Wie heißt das auf Deutsch? {t}"]
to_en = ["Übersetze ins Englische: {t}", "Übersetze den folgenden Text ins Englische:\n\n{t}", "Translate into English: {t}"]
half = len(pairs) // 2
examples["translate"] = [chat(rng.choice(to_de).format(t=p["en"]), p["de"]) for p in pairs[:half]] + [
    chat(rng.choice(to_en).format(t=p["de"]), p["en"]) for p in pairs[half:]
]

# Synthetic corrections.
SWAPS = [("dass", "das"), ("das", "dass"), ("seit", "seid"), ("wieder", "wider"), ("ihm", "ihn"), ("den", "dem"), ("wird", "wirt"), ("Maschine", "Maschiene"), ("vielleicht", "vieleicht"), ("tatsächlich", "tatsächlig")]
SEIN_VERBS = ["gegangen", "gefahren", "gekommen", "geflogen", "gelaufen", "geblieben", "gewesen", "geworden"]


def corrupt(text):
    words = text.split(" ")
    errors = 0
    for _ in range(rng.randint(1, 3)):
        kind = rng.random()
        i = rng.randrange(len(words))
        w = words[i]
        core = re.sub(r"[^\wäöüÄÖÜß]", "", w)
        if kind < 0.3 and i > 0 and core[:1].isupper() and not words[i - 1].endswith((".", "!", "?", ":")):
            words[i] = w.replace(core, core[0].lower() + core[1:], 1)
        elif kind < 0.45:
            for a, b in SWAPS:
                if core == a:
                    words[i] = w.replace(a, b, 1)
                    break
            else:
                continue
        elif kind < 0.55 and w.endswith(",") and i + 1 < len(words) and words[i + 1] in ("dass", "weil", "aber", "obwohl", "wenn", "der", "die", "das"):
            words[i] = w[:-1]
        elif kind < 0.65 and core in SEIN_VERBS:
            joined = " ".join(words)
            for aux, wrong in (("bin", "habe"), ("ist", "hat"), ("sind", "haben"), ("war", "hatte")):
                if f" {aux} " in f" {joined} ":
                    words = f" {joined} ".replace(f" {aux} ", f" {wrong} ", 1).strip().split(" ")
                    break
            else:
                continue
        elif len(core) > 4:
            j = rng.randrange(1, len(core) - 2)
            letters = list(core)
            if rng.random() < 0.5:
                letters[j], letters[j + 1] = letters[j + 1], letters[j]
            else:
                letters.insert(j, letters[j])
            words[i] = w.replace(core, "".join(letters), 1)
        else:
            continue
        errors += 1
    return " ".join(words), errors


sentences = []
for e in oasst + dolly:
    for s in re.split(r"(?<=[.!?])\s+", e["output"].replace("\n", " ")):
        if 40 <= len(s) <= 220 and s[0].isupper() and not re.search(r"[*#`|]|\d\.\d", s):
            sentences.append(s.strip())
rng.shuffle(sentences)
fix_prompts = [
    "Korrigiere die Rechtschreib- und Grammatikfehler und gib nur den korrigierten Text aus: {t}",
    "Korrigiere den folgenden Text und gib nur den korrigierten Text aus:\n\n{t}",
    "Finde und korrigiere die Fehler in diesem Satz. Gib nur den korrigierten Satz aus: {t}",
]
corrections = []
for k in range(0, min(len(sentences), 9000), 2):
    text = " ".join(sentences[k : k + rng.randint(1, 2)])
    wrong, errors = corrupt(text) if rng.random() > 0.1 else (text, 0)
    if errors == 0 and wrong != text:
        continue
    corrections.append(chat(rng.choice(fix_prompts).format(t=wrong), text))
    if len(corrections) >= 4000:
        break
examples["correct"] = corrections

train, test = [], []
for name, rows in examples.items():
    rng.shuffle(rows)
    n_test = max(20, len(rows) // 40)
    test += rows[:n_test]
    train += rows[n_test:]
    print(f"{name:10s} {len(rows):6d}  (test {n_test})")
rng.shuffle(train)
out.mkdir(parents=True, exist_ok=True)
for name, rows in (("train", train), ("test", test)):
    with open(out / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"train {len(train)}, test {len(test)}")
