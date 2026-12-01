"""
Text helpers for memory: what is worth embedding, how to cut it, and which words carry meaning.

Ported unchanged from Aimee (`talk/vectores_chat.py`, `talk/texto.py`), where every rule was
measured: see the comments on each constant.
"""
import json
import re
import unicodedata
from typing import List, Set

#: Longest chunk. paraphrase-multilingual-MiniLM-L12-v2 truncates around 128 word pieces
#: (~450 characters of Spanish): anything past that would not count for the vector.
MAX_CHUNK = 450
#: Shorter than this ("ok", "thanks") carries nothing worth finding later.
MIN_CHUNK = 12

_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")

#: Words that say nothing on their own and therefore never count as a match (es/en). Measured
#: in Aimee: without it "gracias" matched "se está moviendo todo" through "todo".
STOPWORDS = frozenset("""
al algo ante aqui asi con como cual cuando de del desde donde el ella ello en es
esa ese eso esta este esto estoy hasta hay la las le les lo los me mi mucho muy no
nos para por porque que se ser sin sobre su sus todo una uno unos
ya han hazle haz tengo hace mas pero cuanto cuanta cuantos cuantas dime dame
necesito quiero puedes
and for how the what
""".split())
#: Characters compared per word: a poor man's stemmer that pairs llamada/llamadas.
STEM = 5
#: Words shorter than this are ignored ("de", "un", "al").
MIN_WORD = 3

#: The conversational wrapper of a question about the past ("what did I tell you about…",
#: "¿qué te dije del…"). It is not the topic and it dilutes the similarity: measured in Aimee,
#: "¿qué te dije del proveedor de empaques?" scored 0.34 with it and 0.55 without it.
_SAID = (r"(?:te dije|te hab[ií]a dicho|te cont[eé]|te coment[eé]|mencion[eé]|me dijiste|me contaste|"
         r"mencionaste|hablamos|dijimos|quedamos|"
         r"anot[eé]|anotamos|apunt[eé]|apuntamos|"
         r"i (?:told|said|mentioned|noted)|you (?:told|said|mentioned)|did i (?:tell|say|mention)|"
         r"did you (?:tell|say|mention)|did we (?:talk|discuss|say|note)|we (?:talked|said|discussed|agreed|noted)|"
         r"were we talking|wrote down|"
         r"te disse|eu disse|voc[eê] (?:me )?disse|mencionei|mencionou|falamos|combinamos|anotamos)")
_SAID_RE = re.compile(rf"\b{_SAID}\b", re.IGNORECASE)
_WRAPPER = re.compile(rf"{_SAID}|^\s*¿?\s*(?:recuerdas|te acuerdas( de)?|do you remember|"
                      r"remember|(?:voc[eê] )?(?:se )?lembra( de)?)\b|\b(?:que|lo que|what|o que)\b",
                      re.IGNORECASE)


def readable_text(message: str) -> str:
    """
    What a stored message says. A structured answer (a chart, a map) is stored as JSON:
    its `summary`/`text` counts, never the raw figures. Tags and links are dropped.
    """
    text = (message or "").strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if isinstance(data, dict):
            text = str(data.get("summary") or data.get("text") or "")
    text = _URL.sub(" ", _TAG.sub(" ", text))
    return " ".join(text.split())


def chunks(message: str) -> List[str]:
    """Sentences grouped up to MAX_CHUNK; a longer sentence is cut by force."""
    text = readable_text(message)
    if len(text) < MIN_CHUNK:
        return []
    out, current = [], ""
    for sentence in _SENTENCE.split(text):
        while len(sentence) > MAX_CHUNK:
            if current:
                out.append(current)
                current = ""
            out.append(sentence[:MAX_CHUNK])
            sentence = sentence[MAX_CHUNK:]
        if current and len(current) + 1 + len(sentence) > MAX_CHUNK:
            out.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        out.append(current)
    return [c for c in out if len(c) >= MIN_CHUNK]


def without_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", (text or "").lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def content_words(text: str) -> Set[str]:
    """The words that actually say something, cut to their approximate stem."""
    return {
        w[:STEM]
        for w in re.sub(r"[^a-z0-9\s+]", " ", without_accents(text)).split()
        if w not in STOPWORDS and len(w) >= MIN_WORD
    }


def asks_what_was_said(question: str) -> bool:
    """Is it about the conversation itself ("what did I tell you", "¿de qué hablamos…")? Then a
    date in it is *when it was said*; otherwise a date is part of the topic."""
    return bool(_SAID_RE.search(question or ""))


def strip_wrapper(question: str) -> str:
    """The question without "what did I tell you…": what is left is the topic."""
    return " ".join(_WRAPPER.sub(" ", question or "").split()) or (question or "")
