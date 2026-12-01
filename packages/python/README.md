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
              conversation="chat-1", window=recent_messages)
# [{'source_id': 42, 'conversation': 'chat-1', 'role': 'user', 'ts': '…', 'chunk': '…', 'score': 0.61}]

memory.forget_conversation(conn, "chat-1")
```

- One database per person keeps people apart: nothing crosses files.
- `recall` drops the question's conversational wrapper ("what did I tell you about…"), skips what
  is already in `window`, and only returns chunks that are very similar, or similar and sharing
  content words with the question (cosine alone does not separate signal from noise).
- Vectors are stored with their `model`: changing models never mixes vector spaces.

### Measuring

```bash
pip install sentence-transformers
python -m orbit.eval --show                        # memory evaluation set (es/en/pt)
python bench/bench_memory.py                       # search latency at realistic sizes
PYTHONPATH=src python -m pytest tests              # after `make extension`
```
