"""
What Orbit knows about a person: durable facts, across every conversation.

`orbit.memory` remembers what was *said*, chunk by chunk, inside a conversation. This module
remembers what is *true* about the person ("their boss is Laura Méndez", "allergic to peanuts",
"the year-end party moved to La Terraza"), in their database, for every conversation:

- `might_hold_fact(text)` decides without a model whether a message could state a fact: most
  messages are questions or requests, and only the rest is worth a model call.
- `learn(...)` asks the caller's model (`llm(system, user) -> str`; Orbit knows no provider) to
  extract the facts, each under a stable key. A fact replaces an active one with its key when both
  are about the same thing (`SAME_FACT`): the newest value is the one that counts. The key alone is
  not trusted, models reuse keys for unrelated facts.
- `recall(...)` finds the facts that answer a question (vectors + full text, the same gate as
  `orbit.memory`), in every conversation.
- `forget(...)` deletes what matches ("forget what I told you about my boss"), with the chunks of
  the messages it came from.
"""
import json
import re
import sqlite3
from typing import Callable, Dict, List, Optional, Sequence

from orbit import memory
from orbit.text import content_words, strip_wrapper, without_accents

LLM = Callable[[str, str], str]

TABLE = "orbit_facts"
FTS = f"{TABLE}_fts"

#: The same gate as chunks: very similar on its own, or similar with a full-text match.
MIN_SCORE = memory.MIN_SCORE
MIN_SCORE_WITH_WORDS = memory.MIN_SCORE_WITH_WORDS
#: Facts known to the extractor, so it can reuse their keys (newest first).
KNOWN_FOR_EXTRACTION = 60
#: A new fact replaces an active one with its key only if they are this similar. The model reuses
#: keys for unrelated facts ("the packaging supplier" took the key of "the shipping carrier" and
#: erased it). MEASURED (paraphrase-multilingual-MiniLM-L12-v2): the same fact restated or updated,
#: 0.50–0.73; different facts, 0.06–0.39.
SAME_FACT = 0.45

_KEY = re.compile(r"^[a-z0-9_]+(?:\.[a-z0-9_]+)*$")

# ── Is it worth a model call? ─────────────────────────────────────────────────

#: Words that announce something about the person or their world (accents removed).
_CUE = re.compile(
    r"\b(?:mi|mis|me llamo|mi nombre|soy|trabajo|vivo|prefiero|me gusta|me gustan|no me gusta|odio|"
    r"alergic[oa]s?|alergia|cumpleanos|cumple|naci|tengo (?:un|una|dos|tres|\d+) (?:hij|perr|gat)|"
    r"estoy casad[oa]|nuestro|nuestra|nuestros|nuestras|"
    r"elegi|elegimos|decidi|decidimos|cambiamos|cambie|pense|planeamos|quedamos en|"
    r"my|i'm|i am|i work|i live|i prefer|i like|i love|i hate|allergic|allergy|birthday|i was born|"
    r"our|we use|we switched|we chose|we picked|we decided|we planned|we moved|i decided|i chose|"
    r"meu|minha|meus|minhas|me chamo|sou|trabalho|moro|prefiro|gosto|odeio|aniversario|nasci|"
    r"nosso|nossa|nossos|nossas|mudamos|escolhemos|escolhi|decidimos|decidi|planejamos)\b")
_DIGIT = re.compile(r"\d")
#: A capitalized word that does not start a sentence: a name ("Rodrigo", "La Terraza", "Priya"),
#: or an acronym anywhere ("DHL", "PDF").
_PROPER = re.compile(r"(?<![.!?¿¡]\s)(?<!^)\b[A-ZÁÉÍÓÚÑ][a-záéíóúñü]+|\b[A-Z]{2,}\b")


def might_hold_fact(text: str) -> bool:
    """
    Could this message state a durable fact? A statement (not a question) with a personal cue,
    a name inside the sentence or a figure. False negatives cost a fact; false positives, a short
    model call that returns nothing.
    """
    t = (text or "").strip()
    if len(t) < 15 or "?" in t or "¿" in t:
        return False
    return bool(_CUE.search(without_accents(t)) or _DIGIT.search(t) or _PROPER.search(t))


# ── Storage ───────────────────────────────────────────────────────────────────


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            id INTEGER PRIMARY KEY,
            key TEXT NOT NULL,              -- stable name of the fact ("boss.name")
            statement TEXT NOT NULL,        -- the fact, in the person's language
            source_id INTEGER,              -- the message it came from
            conversation TEXT,
            ts TEXT,
            model TEXT NOT NULL,
            embedding BLOB NOT NULL,
            active INTEGER NOT NULL DEFAULT 1   -- 0 once a newer value replaced it
        )
    """)
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_key ON {TABLE}(key, active)")
    had_fts = conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (FTS,)).fetchone()
    conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {FTS} USING fts5("
                 f"statement, content='{TABLE}', content_rowid='id', tokenize='unicode61 remove_diacritics 2')")
    conn.execute(f"CREATE TRIGGER IF NOT EXISTS {TABLE}_ai AFTER INSERT ON {TABLE} BEGIN "
                 f"INSERT INTO {FTS}(rowid, statement) VALUES (new.id, new.statement); END")
    conn.execute(f"CREATE TRIGGER IF NOT EXISTS {TABLE}_ad AFTER DELETE ON {TABLE} BEGIN "
                 f"INSERT INTO {FTS}({FTS}, rowid, statement) VALUES ('delete', old.id, old.statement); END")
    if not had_fts:
        conn.execute(f"INSERT INTO {FTS}({FTS}) VALUES ('rebuild')")


def known(conn: sqlite3.Connection, limit: int = KNOWN_FOR_EXTRACTION) -> List[Dict[str, str]]:
    """The current facts (newest first): what the extractor needs to reuse keys."""
    if not _exists(conn):
        return []
    rows = conn.execute(f"SELECT key, statement, ts FROM {TABLE} WHERE active = 1 "
                        "ORDER BY COALESCE(ts, '') DESC, id DESC LIMIT ?", (limit,)).fetchall()
    return [{"key": k, "statement": s, "ts": ts} for k, s, ts in rows]


def _vector(blob: bytes, dimension: int) -> tuple:
    return memory._unpack(blob, "FLOAT16" if len(blob) == 2 * dimension else "FLOAT32")


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) if len(a) == len(b) else 0.0


def remember(conn: sqlite3.Connection, facts: Sequence[Dict[str, str]], *, embed, model: str,
             source_id: Optional[int] = None, conversation: Optional[str] = None,
             ts: Optional[str] = None) -> int:
    """
    Stores facts. One replaces the active facts with its key that are about the same thing
    (similarity ≥ SAME_FACT); a different fact under a reused key lives next to them.
    Returns how many went in.
    """
    good = [f for f in facts if _KEY.match(f.get("key") or "") and (f.get("statement") or "").strip()]
    if not good:
        return 0
    ensure_schema(conn)
    vectors = [memory._unit(v) for v in embed([f["statement"].strip() for f in good])]
    for f, v in zip(good, vectors):
        for old_id, blob in conn.execute(f"SELECT id, embedding FROM {TABLE} WHERE key = ? AND active = 1 "
                                         "AND model = ?", (f["key"], model)).fetchall():
            if _cosine(v, _vector(blob, len(v))) >= SAME_FACT:
                conn.execute(f"UPDATE {TABLE} SET active = 0 WHERE id = ?", (old_id,))
        conn.execute(f"INSERT INTO {TABLE} (key, statement, source_id, conversation, ts, model, embedding) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (f["key"], f["statement"].strip()[:300], source_id, conversation, ts, model,
                      memory._pack(v, memory.DEFAULT_TYPE)))
    conn.commit()
    return len(good)


# ── Extraction ────────────────────────────────────────────────────────────────

SYSTEM = "You extract durable facts from one message a person wrote to an assistant. Reply with JSON only."


def extraction_prompt(message: str, known_facts: Sequence[Dict[str, str]]) -> str:
    listed = "\n".join(f"- {f['key']}: {f['statement']}" for f in known_facts) or "(none)"
    return f"""Facts already known about this person (key: statement):
{listed}

Message from the person:
{message}

Extract what this message states that will still be true next week, about the person or their world:
names and roles of people around them, their preferences, allergies, birthdays and important dates,
where they work or live, the tools, suppliers, plans and decisions they mention (and their figures,
codes and dates). Not facts: requests, questions, greetings, what they are doing right now, opinions
about the conversation.

For each fact give a short stable key in English snake_case, with dots for parts (e.g. "boss.name",
"allergy", "reports.preferred_day", "year_end_party.venue"), and a statement in third person and
self-contained, written in THE SAME LANGUAGE AS THE MESSAGE, keeping its names and figures as written
(an English message gives "The person is allergic to peanuts."; a Spanish one, "La jefa de la persona se
llama Laura Méndez.").
If the message updates or corrects a known fact, reuse its key exactly: the new value replaces it, and the
statement also says what it replaces (e.g. "The company now ships new orders with FedEx (before: DHL).").

Reply {{"facts": [{{"key": "...", "statement": "..."}}]}}, or {{"facts": []}} if there is nothing."""


def parse(reply: str) -> List[Dict[str, str]]:
    """The facts in the model's reply; anything malformed is dropped, never raised."""
    try:
        start, end = reply.index("{"), reply.rindex("}") + 1
        data = json.loads(reply[start:end])
    except (ValueError, TypeError):
        return []
    out = []
    for f in (data.get("facts") or []) if isinstance(data, dict) else []:
        if isinstance(f, dict) and isinstance(f.get("key"), str) and isinstance(f.get("statement"), str):
            key = f["key"].strip().lower()
            if _KEY.match(key) and f["statement"].strip():
                out.append({"key": key, "statement": f["statement"].strip()})
    return out


def learn(conn: sqlite3.Connection, message: str, *, llm: LLM, embed, model: str,
          source_id: Optional[int] = None, conversation: Optional[str] = None,
          ts: Optional[str] = None) -> List[Dict[str, str]]:
    """Extracts and stores the facts of one message of the person. Returns them."""
    if not might_hold_fact(message):
        return []
    found = parse(llm(SYSTEM, extraction_prompt(message, known(conn))))
    remember(conn, found, embed=embed, model=model, source_id=source_id,
             conversation=conversation, ts=ts)
    return found


# ── Recall and forgetting ─────────────────────────────────────────────────────


def recall(conn: sqlite3.Connection, question: str, *, embed, model: str, k: int = 3,
           min_score: float = MIN_SCORE, min_score_with_words: float = MIN_SCORE_WITH_WORDS) -> List[dict]:
    """The current facts that answer `question`, from every conversation of this database."""
    if not question or not _exists(conn):
        return []
    topic = strip_wrapper(question)
    rows = conn.execute(f"SELECT id, key, statement, conversation, ts, embedding FROM {TABLE} "
                        "WHERE active = 1 AND model = ?", (model,)).fetchall()
    if not rows:
        return []
    q = memory._unit(embed([topic or question])[0])
    lexical = set()
    words = sorted(content_words(topic))
    if words:
        ensure_schema(conn)
        match = " OR ".join(f'"{w}"*' for w in words)
        lexical = {r[0] for r in conn.execute(f"SELECT rowid FROM {FTS} WHERE {FTS} MATCH ?", (match,))}
    found = []
    for fid, key, statement, conversation, ts, blob in rows:
        score = _cosine(q, _vector(blob, len(q)))
        if score >= min_score or (fid in lexical and score >= min_score_with_words):
            found.append({"id": fid, "key": key, "statement": statement, "conversation": conversation,
                          "ts": ts, "score": float(score)})
    found.sort(key=lambda f: -f["score"])
    found = found[:k]
    for f in found:
        f.pop("id")
    return found


def forget(conn: sqlite3.Connection, about: str, *, embed, model: str) -> List[str]:
    """
    Deletes the facts about `about` ("lo de mi jefa"), the older versions they replaced (same key
    and about the same thing), and the chunks of the messages they came from: what is forgotten is
    not recalled any other way. Returns the statements forgotten.
    """
    hits = recall(conn, about, embed=embed, model=model, k=10)
    if not hits:
        return []
    by_statement = {h["statement"] for h in hits}
    keys = sorted({h["key"] for h in hits})
    rows = conn.execute(f"SELECT id, key, statement, source_id, embedding FROM {TABLE} "
                        f"WHERE key IN ({','.join('?' * len(keys))}) AND model = ?", (*keys, model)).fetchall()
    dimension = len(embed([about])[0])
    hit_vectors = [(r[1], _vector(r[4], dimension)) for r in rows if r[2] in by_statement]
    doomed = [r for r in rows if r[2] in by_statement or any(
        k == r[1] and _cosine(v, _vector(r[4], dimension)) >= SAME_FACT for k, v in hit_vectors)]
    ids = [r[0] for r in doomed]
    sources = sorted({r[3] for r in doomed if r[3] is not None})
    conn.execute(f"DELETE FROM {TABLE} WHERE id IN ({','.join('?' * len(ids))})", ids)
    if sources and memory.table_exists(conn):
        memory.ensure_schema(conn)
        # the message it came from and the answer to it ("Got it, PDF reports for Laura"): either
        # would bring back what was just forgotten
        answers = []
        for source in sources:
            row = conn.execute(f"SELECT conversation FROM {memory.TABLE} WHERE source_id = ? LIMIT 1", (source,)).fetchone()
            if row:
                nxt = conn.execute(f"SELECT MIN(source_id) FROM {memory.TABLE} WHERE conversation = ? AND source_id > ? "
                                   "AND role = 'assistant'", (row[0], source)).fetchone()
                if nxt and nxt[0] is not None:
                    answers.append(nxt[0])
        gone = sources + answers
        conn.execute(f"DELETE FROM {memory.TABLE} WHERE source_id IN ({','.join('?' * len(gone))})", gone)
    conn.commit()
    return [h["statement"] for h in hits]


def _exists(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)).fetchone() is not None
