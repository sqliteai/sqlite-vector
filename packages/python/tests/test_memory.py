"""
orbit.memory and orbit.text, against the real extension (build it first: `make extension`).

The embedding model is fake on purpose: one dimension per known word. That is enough to pin
chunking, filtering by conversation, the recall gate and forgetting, with no network or model.
"""
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

import orbit
from orbit import dates, memory, text

WORDS = ["budget", "supplier", "weather", "rain", "invoice", "meeting"]
MODEL = "fake"


def fake_embed(texts):
    """One dimension per known word, plus a little of everything (never a zero vector)."""
    return [[t.lower().count(w) + 1e-3 for w in WORDS] for t in texts]


@pytest.fixture
def conn(tmp_path):
    c = sqlite3.connect(tmp_path / "person.db")
    yield c
    c.close()


@pytest.fixture
def say(conn):
    counter = iter(range(1, 10_000))

    def _say(conversation, text_, role="user", ts="2026-11-30T10:00:00Z"):
        return memory.add(conn, source_id=next(counter), conversation=conversation, role=role,
                          ts=ts, text=text_, embed=fake_embed, model=MODEL)
    return _say


def test_the_extension_loads():
    c = sqlite3.connect(":memory:")
    orbit.load(c)
    orbit.load(c)  # idempotent
    assert c.execute("SELECT vector_version()").fetchone()[0]


# ── Text ──────────────────────────────────────────────────────────────────────


def test_a_long_message_is_several_chunks_none_over_the_limit():
    """The model truncates near 128 tokens: past MAX_CHUNK nothing would count."""
    long = " ".join(["This is a fairly normal test sentence."] * 40)
    parts = text.chunks(long)
    assert len(parts) > 1
    assert all(len(p) <= text.MAX_CHUNK for p in parts)


def test_a_structured_answer_counts_by_its_summary_not_its_json():
    assert text.chunks('{"skill": "chart", "summary": "Monthly sales by supplier", '
                       '"options": {"series": [1, 2, 3]}}') == ["Monthly sales by supplier"]


def test_short_text_tags_and_links_are_not_embedded():
    assert text.chunks("ok") == []
    assert text.chunks("https://media.giphy.com/x.gif") == []
    assert text.chunks("<aimee-ask>hola</aimee-ask>") == []


def test_the_question_loses_its_wrapper():
    """Measured in Aimee: the wrapper dropped the similarity from 0.55 to 0.34."""
    topic = text.strip_wrapper("¿qué te dije del proveedor de empaques?")
    assert "proveedor de empaques" in topic
    assert "dije" not in topic


# ── Search ───────────────────────────────────────────────────────────────────


def test_search_stays_in_the_requested_conversation(conn, say):
    say("c1", "The budget for the supplier is 3,000")
    say("c2", "The budget for the other supplier is higher")
    say("c1", "Tomorrow there will be rain and bad weather")
    found = memory.search(conn, "what was the budget?", embed=fake_embed, model=MODEL, conversation="c1")
    assert {f["conversation"] for f in found} == {"c1"}
    assert "budget" in found[0]["chunk"]


def test_without_a_conversation_it_searches_all(conn, say):
    say("c1", "Tomorrow there will be rain and bad weather")
    say("c2", "The budget for the supplier is 3,000")
    assert memory.search(conn, "budget", embed=fake_embed, model=MODEL, k=1)[0]["conversation"] == "c2"


def test_vectors_of_another_model_are_never_mixed(conn, say):
    say("c1", "The budget for the supplier is 3,000")
    assert memory.search(conn, "budget", embed=fake_embed, model="other-model") == []


def test_sources_can_be_excluded(conn, say):
    say("c1", "The budget for the supplier is 3,000")
    assert memory.search(conn, "budget", embed=fake_embed, model=MODEL, exclude_sources=(1,)) == []


def test_role_and_time_come_back_with_the_chunk(conn, say):
    say("c1", "The budget for the supplier is 3,000", role="assistant", ts="2026-11-29T09:00:00Z")
    found = memory.search(conn, "budget", embed=fake_embed, model=MODEL)[0]
    assert (found["role"], found["ts"]) == ("assistant", "2026-11-29T09:00:00Z")


# ── Recall ───────────────────────────────────────────────────────────────────


def test_a_name_buried_in_a_long_conversation_is_found_by_full_text(conn, say):
    """
    Vectors alone rank a fact out of the top when many messages look alike; full text finds the
    exact word. Here the fake model sees nothing of "Rodrigo" (not one of its words).
    """
    for i in range(30):
        say("c1", f"The meeting about the budget number {i} went fine")
    say("c1", "My shift partner is Rodrigo Salcedo")
    found = memory.recall(conn, "who is Rodrigo?", embed=fake_embed, model=MODEL,
                          conversation="c1", min_score_with_words=0.0)
    assert any("Rodrigo" in f["chunk"] for f in found)


def test_without_a_full_text_match_it_needs_a_high_similarity(conn, say):
    """Cosine alone did not separate (measured): below MIN_SCORE a full-text match is required."""
    say("c1", "Tomorrow there will be rain")
    found = memory.recall(conn, "weather forecast please", embed=fake_embed, model=MODEL,
                          min_score=1.01, min_score_with_words=0.0)
    assert found == []


def test_recall_skips_the_window_and_the_question_itself(conn, say):
    """What is already in the prompt is not brought back, nor the message being answered."""
    say("c1", "The budget for the supplier is 3,000")
    say("c1", "The budget for the invoice is another one")
    say("c1", "what was the budget for the supplier?")
    found = memory.recall(conn, "what was the budget for the supplier?", embed=fake_embed,
                          model=MODEL, conversation="c1",
                          window=["The budget for the invoice is another one"])
    chunks = [f["chunk"] for f in found]
    assert "The budget for the supplier is 3,000" in chunks
    assert "The budget for the invoice is another one" not in chunks
    assert not any(c.startswith("what was") for c in chunks)


def test_recall_on_an_empty_database_is_empty(conn):
    assert memory.recall(conn, "anything", embed=fake_embed, model=MODEL) == []


# ── Dates ────────────────────────────────────────────────────────────────────

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)  # a Monday


@pytest.mark.parametrize("phrase,day", [
    ("¿de qué hablamos ayer?", "2026-11-29"),
    ("what did we talk about yesterday?", "2026-11-29"),
    ("o que falamos ontem?", "2026-11-29"),
    ("¿qué te dije el martes 25?", "2026-11-25"),
    ("¿qué te conté el 26 de noviembre?", "2026-11-26"),
    ("what did I tell you on November 25th?", "2026-11-25"),
    ("what did I tell you on the 26th?", "2026-11-26"),
    ("o que eu te disse no dia 24?", "2026-11-24"),
    ("¿qué anotamos el jueves?", "2026-11-26"),
    ("¿y anteayer?", "2026-11-28"),
])
def test_a_date_in_words_becomes_a_day(phrase, day):
    start, end, _rest, _relative = dates.find_range(phrase, NOW)
    assert start.date().isoformat() == day
    assert end - start == timedelta(days=1)


def test_a_date_is_never_in_the_future_unless_it_says_so():
    """"el 15" on the 30th is the 15th of this month; "el 31" is last month's 31st."""
    assert dates.find_range("¿qué te dije el día 31?", NOW)[0].date().isoformat() == "2026-10-31"
    assert dates.find_range("dame el clima de mañana", NOW)[0].date().isoformat() == "2026-12-01"


def test_last_week_is_monday_to_sunday():
    start, end, _rest, relative = dates.find_range("¿qué hablamos la semana pasada?", NOW)
    assert (start.date().isoformat(), end.date().isoformat(), relative) == ("2026-11-23", "2026-11-30", True)


def test_no_date_no_range():
    assert dates.find_range("¿cuál era el presupuesto?", NOW) is None
    assert dates.find_range("la segunda vez que lo pedí", NOW) is None  # "segunda" is not Monday here


def test_a_question_about_the_conversation_filters_by_the_day_it_was_said(conn, say):
    say("c1", "The budget for the supplier is 3,000", ts="2026-11-25T10:00:00Z")
    say("c1", "Tomorrow there will be rain", ts="2026-11-26T10:00:00Z")
    found = memory.recall(conn, "what did we talk about on November 26th?", embed=fake_embed,
                          model=MODEL, conversation="c1", now=NOW)
    assert [f["chunk"] for f in found] == ["Tomorrow there will be rain"]


def test_a_date_that_is_the_topic_is_not_a_filter(conn, say):
    """"¿qué pasa el 15 de diciembre?" asks about an event on that day, said on another one."""
    say("c1", "The supplier audit is on December 15th", ts="2026-11-25T10:00:00Z")
    found = memory.recall(conn, "what happens on December 15th?", embed=fake_embed, model=MODEL,
                          conversation="c1", now=NOW, min_score_with_words=0.0)
    assert any("audit" in f["chunk"] for f in found)


# ── Pairs ────────────────────────────────────────────────────────────────────


def test_each_recall_brings_the_other_half_of_its_exchange(conn, say):
    say("c1", "How should I plan the budget?", role="user")
    say("c1", "Split the budget by supplier and by month.", role="assistant")
    found = memory.recall(conn, "what did you say about the supplier?", embed=fake_embed,
                          model=MODEL, conversation="c1", min_score_with_words=0.0)
    assert [f["role"] for f in found] == ["assistant"]
    answer = found[0]
    assert answer["pair"] == {"role": "user", "chunk": "How should I plan the budget?"}


def test_a_pair_the_caller_already_has_is_not_repeated(conn, say):
    """Nothing enters the prompt twice: not a pair already in the window, nor one that is a result."""
    say("c1", "How should I plan the budget?", role="user")
    say("c1", "Split the budget by supplier and by month.", role="assistant")
    in_window = memory.recall(conn, "what did you say about the budget by supplier?", embed=fake_embed,
                              model=MODEL, conversation="c1", min_score_with_words=0.0,
                              window=["How should I plan the budget?"])
    assert all(f["pair"] is None for f in in_window)
    both = memory.recall(conn, "budget", embed=fake_embed, model=MODEL, conversation="c1",
                         min_score_with_words=0.0)
    assert len(both) == 2 and all(f["pair"] is None for f in both)


# ── Full-text index ──────────────────────────────────────────────────────────


def test_chunks_stored_before_the_index_existed_get_indexed(conn, say):
    say("c1", "My shift partner is Rodrigo Salcedo")
    conn.execute(f"DROP TABLE {memory.FTS}")
    memory.ensure_schema(conn)
    rows = conn.execute(f"SELECT rowid FROM {memory.FTS} WHERE {memory.FTS} MATCH 'rodrigo'").fetchall()
    assert len(rows) == 1


# ── Storage format ───────────────────────────────────────────────────────────


def test_new_tables_store_half_precision(conn, say):
    """FLOAT16 halves the database with the same recall (measured with orbit.eval)."""
    say("c1", "The budget for the supplier is 3,000")
    size = conn.execute(f"SELECT length(embedding) FROM {memory.TABLE}").fetchone()[0]
    assert size == 2 * len(WORDS)


def test_a_table_with_float32_vectors_keeps_working(conn):
    """Chunks stored before FLOAT16 was the default keep their format: nothing to migrate."""
    import struct
    memory.ensure_schema(conn)
    v = memory._unit(fake_embed(["The budget for the supplier is 3,000"])[0])
    conn.execute(f"INSERT INTO {memory.TABLE} (source_id, conversation, role, ts, chunk, model, embedding) "
                 "VALUES (1, 'c1', 'user', '2026-11-30T10:00:00Z', 'The budget for the supplier is 3,000', ?, ?)",
                 (MODEL, struct.pack(f"<{len(v)}f", *v)))
    memory.add(conn, source_id=2, conversation="c1", text="Tomorrow there will be rain",
               embed=fake_embed, model=MODEL)
    sizes = {r[0] for r in conn.execute(f"SELECT length(embedding) FROM {memory.TABLE}")}
    assert sizes == {4 * len(WORDS)}
    assert "budget" in memory.search(conn, "budget", embed=fake_embed, model=MODEL)[0]["chunk"]


# ── Forgetting ───────────────────────────────────────────────────────────────


def test_a_forgotten_conversation_is_not_found(conn, say):
    say("c1", "The budget for the supplier is 3,000")
    say("c2", "The budget for the invoice is 50")
    assert memory.forget_conversation(conn, "c1") == 1
    assert {f["conversation"] for f in memory.search(conn, "budget", embed=fake_embed, model=MODEL)} == {"c2"}
    assert conn.execute(f"SELECT count(*) FROM {memory.FTS} WHERE {memory.FTS} MATCH 'supplier'").fetchone()[0] == 0


def test_missing_sources_lists_what_has_no_vector_yet(conn, say):
    say("c1", "The budget for the supplier is 3,000")  # source 1
    assert memory.missing_sources(conn, [1, 2, 3], MODEL) == [2, 3]
