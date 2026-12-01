"""
orbit.memory and orbit.text, against the real extension (build it first: `make extension`).

The embedding model is fake on purpose: one dimension per known word. That is enough to pin
chunking, filtering by conversation, the recall gate and forgetting, with no network or model.
"""
import sqlite3

import pytest

import orbit
from orbit import memory, text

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


def test_below_the_score_it_needs_shared_words():
    """Cosine alone did not separate (measured in Aimee): below MIN_SCORE, shared words decide."""
    assert memory.passes({"score": memory.MIN_SCORE + 0.01, "chunk": "unrelated"}, "anything")
    assert memory.passes({"score": memory.MIN_SCORE_WITH_WORDS + 0.01, "chunk": "My boss is Laura"},
                         "who is my boss")
    assert not memory.passes({"score": memory.MIN_SCORE - 0.01, "chunk": "It rains tomorrow"},
                             "overdue tasks today")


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


# ── Forgetting ───────────────────────────────────────────────────────────────


def test_a_forgotten_conversation_is_not_found(conn, say):
    say("c1", "The budget for the supplier is 3,000")
    say("c2", "The budget for the invoice is 50")
    assert memory.forget_conversation(conn, "c1") == 1
    assert {f["conversation"] for f in memory.search(conn, "budget", embed=fake_embed, model=MODEL)} == {"c2"}


def test_missing_sources_lists_what_has_no_vector_yet(conn, say):
    say("c1", "The budget for the supplier is 3,000")  # source 1
    assert memory.missing_sources(conn, [1, 2, 3], MODEL) == [2, 3]
