"""
orbit.facts: what Orbit knows about a person, across conversations.

The model is fake (a function that returns canned JSON) and so are the embeddings: enough to
pin the filter, the parsing, replacement by key, recall across conversations and forgetting.
"""
import json
import sqlite3

import pytest

from orbit import facts, memory

WORDS = ["boss", "laura", "peanuts", "allergic", "party", "terraza", "aurora", "budget"]
MODEL = "fake"


def fake_embed(texts):
    return [[t.lower().count(w) + 1e-3 for w in WORDS] for t in texts]


def llm_returning(*found):
    calls = []

    def llm(system, user):
        calls.append(user)
        return json.dumps({"facts": list(found)})
    llm.calls = calls
    return llm


@pytest.fixture
def conn(tmp_path):
    c = sqlite3.connect(tmp_path / "person.db")
    yield c
    c.close()


@pytest.mark.parametrize("text", [
    "Mi jefa se llama Laura Méndez y prefiere los informes en PDF.",
    "Al final la fiesta de fin de año será en el restaurante La Terraza.",
    "I'm allergic to peanuts, keep that in mind for the team lunch.",
    "O responsável pela segurança é o Tiago Moreira.",
    "El presupuesto de capacitación es de 25 millones.",
])
def test_statements_with_a_fact_pass_the_local_filter(text):
    assert facts.might_hold_fact(text)


@pytest.mark.parametrize("text", [
    "hola", "Gracias por todo", "¿cómo se llama mi jefa?", "what is my boss's name?",
    "Revisé el tablero con el equipo.", "dame el clima de mañana",
])
def test_questions_greetings_and_filler_never_reach_the_model(text):
    assert not facts.might_hold_fact(text)


def test_learn_calls_the_model_only_when_the_filter_lets_it(conn):
    llm = llm_returning({"key": "boss.name", "statement": "The person's boss is Laura."})
    assert facts.learn(conn, "hola", llm=llm, embed=fake_embed, model=MODEL) == []
    assert llm.calls == []
    facts.learn(conn, "My boss is Laura", llm=llm, embed=fake_embed, model=MODEL, conversation="c1")
    assert len(llm.calls) == 1


def test_the_model_sees_the_known_keys_to_reuse_them(conn):
    facts.remember(conn, [{"key": "boss.name", "statement": "The person's boss is Laura."}],
                   embed=fake_embed, model=MODEL)
    llm = llm_returning()
    facts.learn(conn, "My new boss is Ana", llm=llm, embed=fake_embed, model=MODEL)
    assert "boss.name: The person's boss is Laura." in llm.calls[0]


def test_a_malformed_reply_is_dropped_not_raised():
    assert facts.parse("no json here") == []
    assert facts.parse('{"facts": [{"key": "Bad Key!", "statement": "x"}, {"key": "ok.key"}]}') == []
    assert facts.parse('Sure: {"facts": [{"key": "Boss.Name", "statement": " Laura "}]}') == [
        {"key": "boss.name", "statement": "Laura"}]


def test_a_new_value_replaces_the_old_one(conn):
    """The newest value is the one that counts: "al final, La Terraza" replaces "Aurora"."""
    facts.remember(conn, [{"key": "year_end_party.venue", "statement": "The party is at Aurora."}],
                   embed=fake_embed, model=MODEL, ts="2026-11-24T09:00:00Z")
    facts.remember(conn, [{"key": "year_end_party.venue", "statement": "The party moved to Terraza."}],
                   embed=fake_embed, model=MODEL, ts="2026-11-27T09:00:00Z")
    found = facts.recall(conn, "where is the party?", embed=fake_embed, model=MODEL, min_score_with_words=0.0)
    assert [f["statement"] for f in found] == ["The party moved to Terraza."]


def test_a_reused_key_for_another_fact_does_not_erase_it(conn):
    """MEASURED: the model gave "the packaging supplier" the key of "the shipping carrier"."""
    facts.remember(conn, [{"key": "supplier", "statement": "The person is allergic to peanuts."}],
                   embed=fake_embed, model=MODEL)
    facts.remember(conn, [{"key": "supplier", "statement": "The party is at Terraza."}],
                   embed=fake_embed, model=MODEL)
    assert conn.execute(f"SELECT count(*) FROM {facts.TABLE} WHERE active = 1").fetchone()[0] == 2


def test_facts_are_recalled_from_every_conversation(conn):
    facts.remember(conn, [{"key": "allergy", "statement": "The person is allergic to peanuts."}],
                   embed=fake_embed, model=MODEL, conversation="work")
    found = facts.recall(conn, "what am I allergic to?", embed=fake_embed, model=MODEL)
    assert found and found[0]["conversation"] == "work"


def test_nothing_comes_back_without_similarity_or_shared_words(conn):
    facts.remember(conn, [{"key": "allergy", "statement": "The person is allergic to peanuts."}],
                   embed=fake_embed, model=MODEL)
    assert facts.recall(conn, "what's the capital of Australia?", embed=fake_embed, model=MODEL) == []


def test_forget_deletes_the_fact_every_version_and_its_chunks(conn):
    """«Olvida lo de mi jefa»: not recalled as a fact, nor as something said."""
    memory.add(conn, source_id=7, conversation="c1", role="user", text="My boss is Laura and she is great",
               embed=fake_embed, model=MODEL)
    facts.remember(conn, [{"key": "boss.name", "statement": "The person's boss was Ana."}],
                   embed=fake_embed, model=MODEL, source_id=6)
    facts.remember(conn, [{"key": "boss.name", "statement": "The person's boss is Laura."}],
                   embed=fake_embed, model=MODEL, source_id=7)
    forgotten = facts.forget(conn, "my boss Laura", embed=fake_embed, model=MODEL)
    assert forgotten == ["The person's boss is Laura."]
    assert conn.execute(f"SELECT count(*) FROM {facts.TABLE}").fetchone()[0] == 0
    assert memory.search(conn, "boss laura", embed=fake_embed, model=MODEL) == []


def test_forget_also_drops_the_answer_that_repeated_it(conn):
    memory.add(conn, source_id=7, conversation="c1", role="user", text="My boss is Laura and she is great",
               embed=fake_embed, model=MODEL)
    memory.add(conn, source_id=8, conversation="c1", role="assistant", text="Noted: your boss is Laura",
               embed=fake_embed, model=MODEL)
    memory.add(conn, source_id=9, conversation="c1", role="user", text="The budget is approved",
               embed=fake_embed, model=MODEL)
    facts.remember(conn, [{"key": "boss.name", "statement": "The person's boss is Laura."}],
                   embed=fake_embed, model=MODEL, source_id=7)
    facts.forget(conn, "my boss Laura", embed=fake_embed, model=MODEL)
    left = {r[0] for r in conn.execute(f"SELECT source_id FROM {memory.TABLE}")}
    assert left == {9}


def test_forget_without_a_match_forgets_nothing(conn):
    facts.remember(conn, [{"key": "allergy", "statement": "The person is allergic to peanuts."}],
                   embed=fake_embed, model=MODEL)
    assert facts.forget(conn, "the capital of Australia", embed=fake_embed, model=MODEL) == []
    assert conn.execute(f"SELECT count(*) FROM {facts.TABLE}").fetchone()[0] == 1
