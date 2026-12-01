"""
Dates said in words ("yesterday", "el martes 25", "na semana passada") turned into a time range.

Computed by code, never by a model: models get weekdays and relative dates wrong. Spanish,
English and Portuguese. The range is half-open, [start, end), in the timezone of `now`.
"""
import re
from datetime import date, datetime, time, timedelta
from typing import Optional, Tuple

from orbit.text import without_accents

_MONTHS = {
    **{m: i for i, m in enumerate(["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
                                   "septiembre", "octubre", "noviembre", "diciembre"], 1)},
    "setiembre": 9,
    **{m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                   "september", "october", "november", "december"], 1)},
    **{m: i for i, m in enumerate(["janeiro", "fevereiro", "marco", "abril", "maio", "junho", "julho", "agosto",
                                   "setembro", "outubro", "novembro", "dezembro"], 1)},
}
_WEEKDAYS = {
    **{d: i for i, d in enumerate(["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"])},
    **{d: i for i, d in enumerate(["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"])},
    # Portuguese weekdays only with "-feira" or after na/no: "segunda" is also "second" in Spanish.
    **{d: i for i, d in enumerate(["segunda-feira", "terca-feira", "quarta-feira", "quinta-feira", "sexta-feira"])},
}
_PT_SHORT = {"segunda": 0, "terca": 1, "quarta": 2, "quinta": 3, "sexta": 4, "sabado": 5, "domingo": 6}

_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_WEEKDAY = "|".join(sorted(_WEEKDAYS, key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th)?"

_RULES = [
    # relative days (longest first: "esta mañana" is today, "mañana" alone is tomorrow)
    (r"\b(?:esta manana|this morning|hoje de manha|hoje cedo|esta tarde|this afternoon|tonight|esta noche)\b", "today"),
    (r"\b(?:anteayer|antier|antes de ayer|the day before yesterday|anteontem)\b", "-2"),
    (r"\b(?:pasado manana|the day after tomorrow|depois de amanha)\b", "+2"),
    (r"\b(?:hoy|today|hoje)\b", "today"),
    (r"\b(?:ayer|yesterday|ontem)\b", "-1"),
    (r"\b(?:manana|tomorrow|amanha)\b", "+1"),
    (r"\b(?:la )?(?:semana pasada|last week|semana passada)\b", "last-week"),
    (r"\b(?:esta semana|this week)\b", "this-week"),
    (r"\b(?:el )?(?:mes pasado|last month|mes passado)\b", "last-month"),
    # a day of a month
    (rf"\b(\d{{1,2}}){_ORD}\s+(?:de|of)\s+({_MONTH})\b", "day-month"),
    (rf"\b({_MONTH})\s+(\d{{1,2}}){_ORD}\b", "month-day"),
    # a weekday with its day number: "el martes 25"
    (rf"\b(?:{_WEEKDAY})\s+(\d{{1,2}})\b(?!\s*%)", "day"),
    (rf"\b(?:na|no)\s+(?:segunda|terca|quarta|quinta|sexta|sabado|domingo)\s+(\d{{1,2}})\b", "day"),
    # a bare day number: "el día 25", "the 26th", "no dia 24"
    (r"\b(?:el dia|el|no dia|dia|on the|the)\s+(\d{1,2})(?:st|nd|rd|th)\b", "day"),
    (r"\b(?:el dia|no dia|dia)\s+(\d{1,2})\b(?!\s*%)", "day"),
    (r"\bel\s+(\d{1,2})\b(?!\s*(?:%|de\b|\d))", "day"),
    # a weekday alone: its last occurrence before today
    (rf"\b(?:el |on |last )?({_WEEKDAY})\b", "weekday"),
    (r"\b(?:na|no)\s+(segunda|terca|quarta|quinta|sexta|sabado|domingo)\b", "weekday-pt"),
]
_COMPILED = [(re.compile(p), kind) for p, kind in _RULES]


def _midnight(day: date, tz) -> datetime:
    return datetime.combine(day, time(0), tzinfo=tz)


def _past_date(day: int, today: date, month: Optional[int] = None) -> Optional[date]:
    """The most recent date with that day (and month) that is not in the future."""
    if month:
        for year in (today.year, today.year - 1):
            try:
                d = date(year, month, day)
            except ValueError:
                return None
            if d <= today:
                return d
        return None
    year, month = today.year, today.month
    for _ in range(12):
        try:
            d = date(year, month, day)
            if d <= today:
                return d
        except ValueError:
            pass
        year, month = (year, month - 1) if month > 1 else (year - 1, 12)
    return None


_RELATIVE = {"today", "-1", "-2", "+1", "+2", "last-week", "this-week", "last-month", "weekday", "weekday-pt"}


def find_range(text: str, now: datetime) -> Optional[Tuple[datetime, datetime, str, bool]]:
    """
    The first date expression in `text`: (start, end, text without it, relative), or None.
    `relative` is True for "yesterday", "last week", "on Monday"…: words that are never a topic,
    unlike "December 15th". `now` must be timezone-aware: "yesterday" depends on where one is.
    """
    normal = without_accents(text or "")
    same_length = len(normal) == len(text or "")
    tz, today = now.tzinfo, now.date()
    for regex, kind in _COMPILED:
        m = regex.search(normal)
        if not m:
            continue
        start = end = None
        if kind == "today":
            start = today
        elif kind in ("-1", "-2", "+1", "+2"):
            start = today + timedelta(days=int(kind))
        elif kind == "last-week":
            start = today - timedelta(days=today.weekday() + 7)
            end = start + timedelta(days=7)
        elif kind == "this-week":
            start, end = today - timedelta(days=today.weekday()), today + timedelta(days=1)
        elif kind == "last-month":
            first = today.replace(day=1)
            start, end = (first - timedelta(days=1)).replace(day=1), first
        elif kind in ("day-month", "month-day"):
            day_s, month_s = m.groups() if kind == "day-month" else reversed(m.groups())
            start = _past_date(int(day_s), today, _MONTHS[month_s])
        elif kind == "day":
            start = _past_date(int(m.group(1)), today)
        elif kind in ("weekday", "weekday-pt"):
            target = _PT_SHORT[m.group(1)] if kind == "weekday-pt" else _WEEKDAYS[m.group(1)]
            back = (today.weekday() - target) % 7 or 7
            start = today - timedelta(days=back)
        if start is None:
            continue
        end = end or start + timedelta(days=1)
        source = text if same_length else normal
        rest = " ".join((source[:m.start()] + " " + source[m.end():]).split())
        return _midnight(start, tz), _midnight(end, tz), rest, kind in _RELATIVE
    return None
