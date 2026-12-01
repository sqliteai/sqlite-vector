"""
Conversational memory inside SQLite: store what was said, find it again by similarity.

Everything lives in the caller's database (one file per person keeps people apart), in the
`orbit_chunks` table. The caller passes:

    embed(texts: list[str]) -> list of vectors     # any model; Orbit normalizes them
    model: str                                      # stored with each vector, so a model
                                                    # change never mixes spaces

Search is exact (`vector_full_scan`, streaming, so filters run in the same SQL). A chunk enters
a recall when it is very similar, or reasonably similar AND shares content words with the
question: measured in Aimee, cosine alone did not separate signal from noise.
"""
import math
import sqlite3
from array import array
from typing import Callable, Iterable, List, Optional, Sequence

import orbit
from orbit.text import chunks, content_words, readable_text, strip_wrapper

Embed = Callable[[List[str]], Sequence[Sequence[float]]]

TABLE = "orbit_chunks"

#: Similarity that lets a chunk in on its own.
MIN_SCORE = 0.5
#: Similarity that lets a chunk in when it shares content words with the question.
MIN_SCORE_WITH_WORDS = 0.3


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            id INTEGER PRIMARY KEY,
            source_id INTEGER NOT NULL,     -- the caller's id for the message
            conversation TEXT NOT NULL,
            role TEXT,                      -- who said it
            ts TEXT,                        -- when (ISO 8601)
            chunk TEXT NOT NULL,
            model TEXT NOT NULL,
            embedding BLOB NOT NULL         -- FLOAT32, unit length
        )
    """)
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_conversation ON {TABLE}(conversation)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_source ON {TABLE}(source_id)")


def _unit(vector: Iterable[float]) -> array:
    v = array("f", (float(x) for x in vector))
    norm = math.sqrt(sum(x * x for x in v))
    if norm:
        v = array("f", (x / norm for x in v))
    return v


def _prepare(conn: sqlite3.Connection, dimension: int) -> None:
    """The extension and `vector_init`, which its API wants once per connection (it only
    registers the column in memory). `normalized=1`: cosine becomes `1 - dot`."""
    orbit.load(conn)
    ensure_schema(conn)
    conn.execute("SELECT vector_init(?, 'embedding', ?)",
                 (TABLE, f"type=FLOAT32,dimension={dimension},distance=COSINE,normalized=1"))


def add(conn: sqlite3.Connection, *, source_id: int, conversation: str, text: str,
        embed: Embed, model: str, role: Optional[str] = None, ts: Optional[str] = None) -> int:
    """Chunks `text`, embeds it and stores it. Returns how many chunks went in."""
    parts = chunks(text)
    if not parts:
        return 0
    ensure_schema(conn)
    vectors = [_unit(v) for v in embed(parts)]
    conn.executemany(
        f"INSERT INTO {TABLE} (source_id, conversation, role, ts, chunk, model, embedding) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(source_id, conversation, role, ts, c, model, v.tobytes()) for c, v in zip(parts, vectors)],
    )
    conn.commit()
    return len(parts)


def search(conn: sqlite3.Connection, query: str, *, embed: Embed, model: str,
           conversation: Optional[str] = None, k: int = 4,
           exclude_sources: Sequence[int] = ()) -> List[dict]:
    """
    The `k` chunks most similar to `query`, from one conversation or (without it) from all
    of them. No threshold here: `recall` applies it.
    """
    q = _unit(embed([query])[0])
    _prepare(conn, len(q))
    sql = (f"SELECT c.source_id, c.conversation, c.role, c.ts, c.chunk, 1 - s.distance "
           f"FROM vector_full_scan('{TABLE}', 'embedding', ?) AS s "
           f"JOIN {TABLE} c ON c.id = s.rowid WHERE c.model = ?")
    params: list = [q.tobytes(), model]
    if conversation:
        sql += " AND c.conversation = ?"
        params.append(conversation)
    if exclude_sources:
        sql += f" AND c.source_id NOT IN ({','.join('?' * len(exclude_sources))})"
        params.extend(exclude_sources)
    sql += " ORDER BY s.distance LIMIT ?"
    params.append(k)
    return [{"source_id": r[0], "conversation": r[1], "role": r[2], "ts": r[3],
             "chunk": r[4], "score": float(r[5])}
            for r in conn.execute(sql, params).fetchall()]


def passes(found: dict, query: str, min_score: float = MIN_SCORE,
           min_score_with_words: float = MIN_SCORE_WITH_WORDS) -> bool:
    """Very similar, or similar enough and sharing content words with the question."""
    if found["score"] >= min_score:
        return True
    return (found["score"] >= min_score_with_words
            and bool(content_words(query) & content_words(found["chunk"])))


def recall(conn: sqlite3.Connection, question: str, *, embed: Embed, model: str,
           conversation: Optional[str] = None, window: Sequence[str] = (),
           k: int = 4) -> List[dict]:
    """
    What was said before that answers `question`: the question loses its conversational
    wrapper, chunks already in `window` (the recent messages the caller sends anyway) and
    the question itself are left out, and only chunks that `pass` come back.
    `conversation=None` searches every conversation in this database.
    """
    if not question or not table_exists(conn):
        return []
    topic = strip_wrapper(question)
    found = search(conn, topic, embed=embed, model=model, conversation=conversation,
                   k=k + len(window) + 1)
    seen = [readable_text(t) for t in [*window, question] if t]
    return [f for f in found
            if passes(f, topic) and not any(f["chunk"] in s for s in seen)][:k]


def forget_conversation(conn: sqlite3.Connection, conversation: str) -> int:
    """Removes every chunk of a conversation. Returns how many."""
    if not table_exists(conn):
        return 0
    n = conn.execute(f"DELETE FROM {TABLE} WHERE conversation = ?", (conversation,)).rowcount
    conn.commit()
    return n


def missing_sources(conn: sqlite3.Connection, candidates: Sequence[int], model: str) -> List[int]:
    """Which of `candidates` have no chunk for `model` yet (to backfill old messages)."""
    ensure_schema(conn)
    have = {r[0] for r in conn.execute(f"SELECT DISTINCT source_id FROM {TABLE} WHERE model = ?", (model,))}
    return [c for c in candidates if c not in have]


def table_exists(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                        (TABLE,)).fetchone() is not None
