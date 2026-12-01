"""
Latency of orbit.memory search at realistic sizes, with random unit vectors (no model).

    python bench/bench_memory.py [--chunks 20000] [--conversations 50] [--dim 384] [--runs 50]

Reports median and p95 for a search inside one conversation and across all of them. The
embedding time is not included: it is the caller's model, not Orbit.
"""
import argparse
import math
import random
import sqlite3
import statistics
import tempfile
import time
from pathlib import Path

from orbit import memory


def unit(dim):
    v = [random.gauss(0, 1) for _ in range(dim)]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", type=int, default=20000)
    p.add_argument("--conversations", type=int, default=50)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--runs", type=int, default=50)
    a = p.parse_args()
    random.seed(7)

    with tempfile.TemporaryDirectory() as d:
        conn = sqlite3.connect(Path(d) / "bench.db")
        memory.ensure_schema(conn)
        rows = [(i, f"c{i % a.conversations}", "user", "2026-11-30T10:00:00Z", f"chunk {i}",
                 "bench", memory._pack(unit(a.dim), memory.DEFAULT_TYPE)) for i in range(a.chunks)]
        conn.executemany(f"INSERT INTO {memory.TABLE} (source_id, conversation, role, ts, chunk, model, "
                         "embedding) VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
        size_mb = (Path(d) / "bench.db").stat().st_size / 1e6

        queries = [unit(a.dim) for _ in range(a.runs)]
        embed = lambda texts: [queries[embed.i % len(queries)]]  # noqa: E731
        embed.i = 0

        def timed(conversation, hybrid=False):
            times = []
            for i in range(a.runs):
                embed.i = i
                t = time.perf_counter()
                if hybrid:  # vectors + full text + pairs; "chunk" matches every row (worst case)
                    memory.recall(conn, f"chunk {i}", embed=embed, model="bench", conversation=conversation,
                                  min_score_with_words=-1)
                else:
                    memory.search(conn, "q", embed=embed, model="bench", conversation=conversation, k=4)
                times.append((time.perf_counter() - t) * 1000)
            times.sort()
            return statistics.median(times), times[int(len(times) * 0.95) - 1]

        one = timed("c1")
        every = timed(None)
        hybrid = timed("c1", hybrid=True)
        print(f"{a.chunks} chunks · {a.conversations} conversations · dim {a.dim} · "
              f"{memory.DEFAULT_TYPE} · db {size_mb:.1f} MB")
        print(f"  one conversation   median {one[0]:6.2f} ms   p95 {one[1]:6.2f} ms")
        print(f"  all conversations  median {every[0]:6.2f} ms   p95 {every[1]:6.2f} ms")
        print(f"  recall (hybrid)    median {hybrid[0]:6.2f} ms   p95 {hybrid[1]:6.2f} ms")


if __name__ == "__main__":
    main()
