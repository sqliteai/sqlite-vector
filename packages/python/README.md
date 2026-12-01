## Orbit for Python

Vector search and conversational memory inside SQLite. The package compiles the Orbit
extension from this repository's `src/` and ships it inside the wheel: nothing is downloaded.

```bash
pip install "astrolle-orbit @ git+https://github.com/Astrolle/orbit.git@<commit>#subdirectory=packages/python"
```

Building needs a C compiler and `make`. To package an extension built elsewhere, set
`ORBIT_EXTENSION=/path/to/vector.so`.

### The extension

```python
import sqlite3, orbit

conn = sqlite3.connect("example.db")
orbit.load(conn)                                   # idempotent
print(conn.execute("SELECT vector_version(), vector_backend()").fetchone())
```

See the [API reference](../../API.md) for the SQL functions.

### Memory

`orbit.memory` stores what was said in a conversation and finds it again. The caller passes
the embedding model as a function, so Orbit loads no model:

```python
from orbit import memory

embed = lambda texts: my_model.encode(texts)       # list[str] -> list of vectors
memory.add(conn, source_id=42, conversation="chat-1", role="user",
           ts="2026-11-30T10:00:00Z", text="My boss is Laura Méndez", embed=embed, model="my-model")

memory.recall(conn, "what is my boss's name?", embed=embed, model="my-model",
              conversation="chat-1", window=recent_messages, now=datetime.now(ZoneInfo(tz)))
# [{'source_id': 42, 'conversation': 'chat-1', 'role': 'user', 'ts': '…', 'chunk': '…',
#   'score': 0.61, 'pair': {'role': 'assistant', 'chunk': '…'}}]

memory.forget_conversation(conn, "chat-1")
```

- One database per person keeps people apart: nothing crosses files.
- `recall` is hybrid: vectors find what is said differently, full text (FTS5) finds names, codes
  and figures a long conversation pushes out of the vector top; both are fused (reciprocal rank
  fusion). A chunk comes back when it is very similar (≥ 0.6), or similar (≥ 0.3) and matched by
  full text: cosine alone does not separate signal from noise.
- It drops the question's wrapper ("what did I tell you about…") and skips what is already in
  `window`. Each result carries `pair`, the other half of its exchange.
- With `now` (timezone-aware), dates said in words are read by code (`orbit.dates`, es/en/pt):
  "what did we talk about yesterday?" returns that day; in "what happens on December 15th?" the
  date is the topic, not a filter.
- Vectors are stored with their `model`: changing models never mixes vector spaces.
- Vectors are stored in FLOAT16 (half the size, same recall); tables already holding FLOAT32 keep it.
  A search inside one conversation reads only that conversation's rows (a `partition` of the scan).

### Facts about the person

`orbit.facts` keeps what is true about the person ("their boss is Laura", "allergic to peanuts"), for
every conversation. The caller passes its model as a function; Orbit only calls it when a message
could state a fact:

```python
from orbit import facts

llm = lambda system, user: my_llm.complete(system, user)   # returns the JSON text
facts.learn(conn, "My boss is Laura Méndez", llm=llm, embed=embed, model="my-model",
            source_id=42, conversation="chat-1", ts="2026-11-30T10:00:00Z")
facts.recall(conn, "what's my boss's name?", embed=embed, model="my-model")   # any conversation
facts.forget(conn, "my boss", embed=embed, model="my-model")                  # and where it came from
```

A newer value replaces an older one when both are about the same thing ("al final, La Terraza").

### Measuring

```bash
pip install sentence-transformers
python -m orbit.eval --show                        # memory evaluation set (es/en/pt)
python -m orbit.eval --facts                       # …learning facts with a real model (OPENAI_API_KEY)
python bench/bench_memory.py                       # search latency at realistic sizes
PYTHONPATH=src python -m pytest tests              # after `make extension`
```
