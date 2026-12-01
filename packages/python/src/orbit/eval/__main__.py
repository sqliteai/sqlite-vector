"""
Runs the memory evaluation with a real embedding model.

    python -m orbit.eval [--model paraphrase-multilingual-MiniLM-L12-v2] [--noise 300] [--json out.json] [--show]

`--noise N` adds N filler messages to every conversation, like a long real chat: it is where
search quality shows (with ~20 messages per conversation almost anything ranks first).

`--facts` also learns the person's facts (`orbit.facts`) from their messages with a real model
and answers with facts first, then chunks. It needs OPENAI_API_KEY and spends a few cents: the
OpenAI adapter lives only in this evaluation tool, never in the library.

Needs `sentence-transformers` (extra `eval`). No network besides downloading the model once,
no LLM. Prints hits per category; `--show` prints every miss.
"""
import argparse
import json
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path

import os

from orbit import facts as facts_module
from orbit import memory
from orbit.eval.dataset import CONVERSATIONS, NOW, QUESTIONS, noise


def _embedder(name):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name)
    return lambda texts: model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False).tolist()


def _openai_llm():
    """Evaluation only: Orbit itself receives the caller's model as a function (no provider)."""
    from openai import OpenAI

    client = OpenAI()
    model = os.getenv("ORBIT_EVAL_LLM", "gpt-4o-mini")

    def llm(system, user):
        r = client.chat.completions.create(model=model, temperature=0, response_format={"type": "json_object"},
                                           messages=[{"role": "system", "content": system},
                                                     {"role": "user", "content": user}])
        llm.calls += 1
        return r.choices[0].message.content or ""
    llm.calls = 0
    return llm


def judge(item, found):
    """True when the recall is correct for this item."""
    if item.get("none"):
        return not found
    if "date" in item:
        return any((f["ts"] or "").startswith(item["date"]) for f in found)
    expect = item["expect"] if isinstance(item["expect"], list) else [item["expect"]]
    has = lambda text: any(e.lower() in text.lower() for e in expect)  # noqa: E731
    ranks = [i for i, f in enumerate(found) if has(f["chunk"])]
    if not ranks:
        return False
    stale = [i for i, f in enumerate(found) if item.get("stale") and item["stale"] in f["chunk"]
             and not has(f["chunk"])]
    return not stale or ranks[0] < stale[0]


def run(embed, model, noise_per_conversation=0, llm=None, **thresholds):
    results = []
    with tempfile.TemporaryDirectory() as d:
        conn = sqlite3.connect(Path(d) / "eval.db")
        source = 0
        for conversation, messages in CONVERSATIONS.items():
            for role, text, ts in noise(conversation, noise_per_conversation) + messages:
                source += 1
                memory.add(conn, source_id=source, conversation=conversation, role=role, ts=ts,
                           text=text, embed=embed, model=model)
                if llm and role == "user":
                    facts_module.learn(conn, text, llm=llm, embed=embed, model=model,
                                       source_id=source, conversation=conversation, ts=ts)
        for item in QUESTIONS:
            found = memory.recall(conn, item["q"], embed=embed, model=model, conversation=item["scope"],
                                  now=NOW, **thresholds)
            if llm:  # what is known about the person first, then what was said
                known = facts_module.recall(conn, item["q"], embed=embed, model=model)
                found = [{"chunk": f["statement"], "ts": f["ts"], "score": f["score"]} for f in known] + found
            results.append({**item, "ok": judge(item, found),
                            "found": [(round(f["score"], 3), f["chunk"][:60]) for f in found]})
        conn.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--noise", type=int, default=0)
    parser.add_argument("--min-score", type=float, default=memory.MIN_SCORE)
    parser.add_argument("--min-score-with-words", type=float, default=memory.MIN_SCORE_WITH_WORDS)
    parser.add_argument("--facts", action="store_true")
    parser.add_argument("--json")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    llm = _openai_llm() if args.facts else None
    results = run(_embedder(args.model), args.model, args.noise, llm=llm, min_score=args.min_score,
                  min_score_with_words=args.min_score_with_words)
    by = defaultdict(lambda: [0, 0])
    for r in results:
        by[r["category"]][0] += r["ok"]
        by[r["category"]][1] += 1
    print(f"model: {args.model} · noise: {args.noise} per conversation · "
          f"min_score {args.min_score} · with words {args.min_score_with_words}"
          + (f" · facts ({llm.calls} model calls)" if llm else ""))
    for category, (ok, total) in by.items():
        print(f"  {category:18} {ok:3}/{total}")
    positives = [r for r in results if not r.get("none")]
    negatives = [r for r in results if r.get("none")]
    print(f"  {'positives':18} {sum(r['ok'] for r in positives):3}/{len(positives)}")
    print(f"  {'negatives clean':18} {sum(r['ok'] for r in negatives):3}/{len(negatives)}")
    if args.show:
        for r in results:
            if not r["ok"]:
                print(f"\nMISS [{r['category']}] {r['q']}\n   → {r['found']}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
