"""
Conversational memory inside SQLite: store what was said, find it again.

Everything lives in the caller's database (one file per person keeps people apart), in the
`orbit_chunks` table and its full-text index `orbit_chunks_fts` (FTS5, kept in sync by
triggers). The caller passes:

    embed(texts: list[str]) -> list of vectors     # any model; Orbit normalizes them
    model: str                                      # stored with each vector, so a model
                                                    # change never mixes spaces

Recall is hybrid. Vectors (`vector_full_scan`) find what is said differently; full text finds
names, codes and figures that a long conversation pushes out of the vector top. Both rankings
are fused (reciprocal rank fusion), and a chunk only comes back when it is very similar, or
similar enough AND matched by full text: cosine alone does not separate signal from noise
(measured with `python -m orbit.eval`). Dates said in words ("yesterday", "el martes 25") are
turned into a time range by code (`orbit.dates`).
"""
import math
import sqlite3
import struct
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import orbit
from orbit import dates
from orbit.text import asks_what_was_said, chunks, content_words, readable_text, strip_wrapper

Embed = Callable[[List[str]], Sequence[Sequence[float]]]

TABLE = "orbit_chunks"
FTS = f"{TABLE}_fts"

#: Similarity that lets a chunk in on its own, without any full-text match.
MIN_SCORE = 0.6
#: Similarity that lets a chunk in when full text also matched it.
MIN_SCORE_WITH_WORDS = 0.3
#: How many candidates each ranking contributes before fusing.
CANDIDATES = 20
#: Reciprocal rank fusion constant (the usual 60).
RRF_K = 60

#: How new tables store vectors. FLOAT16 halves the database (measured: 210 → 108 MB for
#: 100,000 chunks of 384 dimensions) with the same recall (`orbit.eval` identical) and the
#: same speed. A table that already holds FLOAT32 vectors keeps that format.
DEFAULT_TYPE = "FLOAT16"
_FORMATS = {"FLOAT16": ("e", 2), "FLOAT32": ("f", 4)}


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            id INTEGER PRIMARY KEY,
            source_id INTEGER NOT NULL,     -- the caller's id for the message
            conversation TEXT NOT NULL,
            role TEXT,                      -- who said it
            ts TEXT,                        -- when (ISO 8601, UTC)
            chunk TEXT NOT NULL,
            model TEXT NOT NULL,
            embedding BLOB NOT NULL         -- FLOAT16 (or FLOAT32 in older tables), unit length
        )
    """)
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_conversation ON {TABLE}(conversation)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_source ON {TABLE}(source_id)")
    had_fts = conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (FTS,)).fetchone()
    conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {FTS} USING fts5("
                 f"chunk, content='{TABLE}', content_rowid='id', tokenize='unicode61 remove_diacritics 2')")
    conn.execute(f"CREATE TRIGGER IF NOT EXISTS {TABLE}_ai AFTER INSERT ON {TABLE} BEGIN "
                 f"INSERT INTO {FTS}(rowid, chunk) VALUES (new.id, new.chunk); END")
    conn.execute(f"CREATE TRIGGER IF NOT EXISTS {TABLE}_ad AFTER DELETE ON {TABLE} BEGIN "
                 f"INSERT INTO {FTS}({FTS}, rowid, chunk) VALUES ('delete', old.id, old.chunk); END")
    if not had_fts:  # chunks stored before the index existed
        conn.execute(f"INSERT INTO {FTS}({FTS}) VALUES ('rebuild')")


def _unit(vector: Iterable[float]) -> List[float]:
    v = [float(x) for x in vector]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm else v


def _vector_type(conn: sqlite3.Connection, model: str, dimension: int) -> str:
    """The format this table already uses for `model` (from a stored vector's size), or the default."""
    row = conn.execute(f"SELECT length(embedding) FROM {TABLE} WHERE model = ? LIMIT 1", (model,)).fetchone()
    if row:
        for name, (_code, size) in _FORMATS.items():
            if row[0] == size * dimension:
                return name
    return DEFAULT_TYPE


def _pack(v: Sequence[float], vector_type: str) -> bytes:
    code, _size = _FORMATS[vector_type]
    return struct.pack(f"<{len(v)}{code}", *v)


def _unpack(blob: bytes, vector_type: str) -> tuple:
    code, size = _FORMATS[vector_type]
    return struct.unpack(f"<{len(blob) // size}{code}", blob)


def _prepare(conn: sqlite3.Connection, dimension: int, vector_type: str) -> None:
    """
    The extension and `vector_init`. `normalized=1`: cosine becomes `1 - dot`.
    `partition=conversation`: a search inside one conversation reads only its rows (through
    the conversation index), instead of scanning every conversation and filtering after.
    Once a table is registered in a connection, `vector_init` returns without touching the
    database; the options are persisted, so other connections can scan without it.
    """
    orbit.load(conn)
    ensure_schema(conn)
    conn.execute("SELECT vector_init(?, 'embedding', ?)",
                 (TABLE, f"type={vector_type},dimension={dimension},distance=COSINE,normalized=1,"
                         "partition=conversation"))


def _utc(moment: Optional[datetime]) -> Optional[str]:
    """Comparable with stored `ts` strings ("2026-11-30T10:00:00Z", with or without fraction)."""
    if moment is None:
        return None
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _filters(model, conversation, since, until, exclude_sources, alias="c"):
    sql, params = f" AND {alias}.model = ?", [model]
    if conversation:
        sql += f" AND {alias}.conversation = ?"
        params.append(conversation)
    if since:
        sql += f" AND {alias}.ts >= ?"
        params.append(since)
    if until:
        sql += f" AND {alias}.ts < ?"
        params.append(until)
    if exclude_sources:
        sql += f" AND {alias}.source_id NOT IN ({','.join('?' * len(exclude_sources))})"
        params.extend(exclude_sources)
    return sql, params


_COLUMNS = "c.id, c.source_id, c.conversation, c.role, c.ts, c.chunk"


def _row(r, score) -> dict:
    return {"id": r[0], "source_id": r[1], "conversation": r[2], "role": r[3], "ts": r[4],
            "chunk": r[5], "score": float(score)}


def add(conn: sqlite3.Connection, *, source_id: int, conversation: str, text: str,
        embed: Embed, model: str, role: Optional[str] = None, ts: Optional[str] = None) -> int:
    """Chunks `text`, embeds it and stores it. Returns how many chunks went in."""
    parts = chunks(text)
    if not parts:
        return 0
    ensure_schema(conn)
    vectors = [_unit(v) for v in embed(parts)]
    vector_type = _vector_type(conn, model, len(vectors[0]))
    conn.executemany(
        f"INSERT INTO {TABLE} (source_id, conversation, role, ts, chunk, model, embedding) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(source_id, conversation, role, ts, c, model, _pack(v, vector_type)) for c, v in zip(parts, vectors)],
    )
    conn.commit()
    return len(parts)


def _vector_search(conn, q: List[float], model, conversation, k, since=None, until=None, exclude_sources=()):
    vector_type = _vector_type(conn, model, len(q)) if table_exists(conn) else DEFAULT_TYPE
    _prepare(conn, len(q), vector_type)
    # the conversation goes to the scan itself (its partition), the rest is filtered by SQL
    where, params = _filters(model, None, since, until, exclude_sources)
    part = " AND s.part = ?" if conversation else ""
    sql = (f"SELECT {_COLUMNS}, 1 - s.distance FROM vector_full_scan('{TABLE}', 'embedding', ?) AS s "
           f"JOIN {TABLE} c ON c.id = s.rowid WHERE 1 = 1{part}{where} ORDER BY s.distance LIMIT ?")
    args = [_pack(q, vector_type), *([conversation] if conversation else []), *params, k]
    return [_row(r, r[6]) for r in conn.execute(sql, args).fetchall()]


def _text_search(conn, topic: str, q: List[float], model, conversation, k, since=None, until=None,
                 exclude_sources=()):
    """Full-text candidates (any content word, by prefix), each with its cosine to `q`."""
    words = sorted(content_words(topic))
    if not words:
        return []
    ensure_schema(conn)
    match = " OR ".join(f'"{w}"*' for w in words)
    where, params = _filters(model, conversation, since, until, exclude_sources)
    sql = (f"SELECT {_COLUMNS}, c.embedding FROM {FTS} f JOIN {TABLE} c ON c.id = f.rowid "
           f"WHERE {FTS} MATCH ?{where} ORDER BY bm25({FTS}) LIMIT ?")
    vector_type = _vector_type(conn, model, len(q))
    out = []
    for r in conn.execute(sql, [match, *params, k]).fetchall():
        v = _unpack(r[6], vector_type)
        out.append(_row(r, sum(a * b for a, b in zip(q, v)) if len(v) == len(q) else 0.0))
    return out


def search(conn: sqlite3.Connection, query: str, *, embed: Embed, model: str,
           conversation: Optional[str] = None, k: int = 4,
           exclude_sources: Sequence[int] = ()) -> List[dict]:
    """
    The `k` chunks most similar to `query` by vectors alone, from one conversation or (without
    it) from all of them. No threshold and no full text: `recall` is the hybrid one.
    """
    q = _unit(embed([query])[0])
    found = _vector_search(conn, q, model, conversation, k, exclude_sources=exclude_sources)
    for f in found:
        f.pop("id")
    return found


def _pair(conn, found: dict, model: str) -> Optional[dict]:
    """The other half of the exchange: the answer to a question, the question of an answer."""
    if found["role"] not in ("user", "assistant"):
        return None
    after = found["role"] == "user"
    row = conn.execute(
        f"SELECT role, chunk FROM {TABLE} WHERE conversation = ? AND model = ? AND role != ? "
        f"AND source_id {'>' if after else '<'} ? ORDER BY source_id {'ASC' if after else 'DESC'}, "
        f"id {'ASC' if after else 'DESC'} LIMIT 1",
        (found["conversation"], model, found["role"], found["source_id"])).fetchone()
    return {"role": row[0], "chunk": row[1]} if row else None


def recall(conn: sqlite3.Connection, question: str, *, embed: Embed, model: str,
           conversation: Optional[str] = None, window: Sequence[str] = (), k: int = 4,
           now: Optional[datetime] = None, min_score: float = MIN_SCORE,
           min_score_with_words: float = MIN_SCORE_WITH_WORDS) -> List[dict]:
    """
    What was said before that answers `question`.

    - The question loses its conversational wrapper ("what did I tell you about…").
    - With `now` (timezone-aware), a date in a question about the conversation ("what did we
      talk about yesterday?") becomes a time range; if nothing else is asked, that day's chunks
      come back in order. In any other question a relative date ("tomorrow") leaves the topic
      and an absolute one ("December 15th") stays in it: it is what is being asked about.
    - Vector and full-text candidates are fused; a chunk comes back when its similarity reaches
      `min_score`, or `min_score_with_words` with a full-text match.
    - Chunks already in `window` (the recent messages the caller sends anyway) and the question
      itself are left out. Each result carries `pair`: the other half of its exchange.

    `conversation=None` searches every conversation in this database.
    """
    if not question or not table_exists(conn):
        return []
    topic = strip_wrapper(question)
    since = until = None
    if now is not None:
        found_range = dates.find_range(topic, now)
        if found_range:
            start, end, rest, relative = found_range
            if asks_what_was_said(question):
                since, until, topic = _utc(start), _utc(end), rest
            elif relative:
                topic = rest
    seen = [readable_text(t) for t in [*window, question] if t]

    def fresh(f):
        return not any(f["chunk"] in s for s in seen)

    ranged = None
    if since:
        ensure_schema(conn)
        where, params = _filters(model, conversation, since, until, ())
        ranged = [_row(r, 1.0) for r in conn.execute(
            f"SELECT {_COLUMNS} FROM {TABLE} c WHERE 1 = 1{where} ORDER BY c.ts, c.id", params).fetchall()]
        ranged = [f for f in ranged if fresh(f)]
        if not content_words(topic):
            return _with_pairs(conn, ranged[:k], model, seen)

    q = _unit(embed([topic or question])[0])
    by_vector = _vector_search(conn, q, model, conversation, CANDIDATES, since, until)
    by_text = _text_search(conn, topic, q, model, conversation, CANDIDATES, since, until)

    fused: Dict[int, dict] = {}
    for ranking, lexical in ((by_vector, False), (by_text, True)):
        for rank, f in enumerate(ranking):
            entry = fused.setdefault(f["id"], {**f, "rrf": 0.0, "lexical": False})
            entry["rrf"] += 1.0 / (RRF_K + rank + 1)
            entry["lexical"] = entry["lexical"] or lexical
    chosen = [f for f in sorted(fused.values(), key=lambda f: -f["rrf"])
              if fresh(f) and (f["score"] >= min_score
                               or (f["lexical"] and f["score"] >= min_score_with_words))]
    if not chosen and ranged:
        # A date and a topic that matched nothing: what was said that day still answers.
        chosen = ranged
    for f in chosen:
        f.pop("rrf", None)
        f.pop("lexical", None)
    return _with_pairs(conn, chosen[:k], model, seen)


def _with_pairs(conn, found: List[dict], model: str, seen: Sequence[str] = ()) -> List[dict]:
    """
    Adds each result's `pair`, unless the caller already has it: a pair that is in the window
    (or is the question) or that came back as a result of its own would enter the prompt twice.
    """
    chunks_found = {f["chunk"] for f in found}
    for f in found:
        pair = _pair(conn, f, model)
        if pair and (pair["chunk"] in chunks_found or any(pair["chunk"] in s for s in seen)):
            pair = None
        f["pair"] = pair
        f.pop("id", None)
    return found


def forget_conversation(conn: sqlite3.Connection, conversation: str) -> int:
    """Removes every chunk of a conversation (and its full-text entries). Returns how many."""
    if not table_exists(conn):
        return 0
    ensure_schema(conn)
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
