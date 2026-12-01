"""
Orbit: vector search and conversational memory inside SQLite.

    import sqlite3, orbit
    conn = sqlite3.connect("person.db")
    orbit.load(conn)                       # the C extension (vector_init, vector_full_scan…)

    from orbit import memory
    memory.add(conn, source_id=1, conversation="c1", role="user", ts="2026-11-30T10:00:00Z",
               text="My boss is Laura", embed=embed, model="my-model")
    memory.recall(conn, "what is my boss's name?", embed=embed, model="my-model", conversation="c1")

`embed(texts) -> list of vectors` is passed in by the caller: Orbit does not load models.
"""
import os
import sqlite3
from pathlib import Path

__version__ = "0.1.0"

_NAMES = ("vector.so", "vector.dylib", "vector.dll")


def extension_path() -> str:
    """
    Where the compiled extension is, without its file suffix (as `load_extension` wants it).

    Looked up in this order: ORBIT_EXTENSION, the copy shipped in the wheel (`orbit/lib`),
    and `dist/` of the source tree (development, after `make extension`).
    """
    candidates = []
    if os.environ.get("ORBIT_EXTENSION"):
        candidates.append(Path(os.environ["ORBIT_EXTENSION"]))
    here = Path(__file__).resolve().parent
    candidates += [here / "lib" / n for n in _NAMES]
    candidates += [p / "dist" / n for p in here.parents for n in _NAMES]
    for path in candidates:
        if path.is_file():
            return str(path.with_suffix(""))
    raise FileNotFoundError("Orbit extension not found: build it with `make extension` "
                            "or set ORBIT_EXTENSION")


def load(conn: sqlite3.Connection) -> None:
    """Loads the extension into `conn` once. Idempotent."""
    try:
        conn.execute("SELECT vector_version()")
        return
    except sqlite3.OperationalError:
        pass
    conn.enable_load_extension(True)
    try:
        conn.load_extension(extension_path())
    finally:
        conn.enable_load_extension(False)
