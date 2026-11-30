<p align="center">
  <a href="https://astrolle.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/astrolle-logo-light.svg">
      <img src="docs/assets/astrolle-logo-dark.svg" alt="Astrolle" height="36">
    </picture>
  </a>
</p>

<h1 align="center">Orbit</h1>

<p align="center">
  <strong>Find what is related, right where your data lives.</strong><br>
  Vector search inside SQLite, on the phone, in the browser, at the edge and on the server.
</p>

<p align="center">
  <a href="https://astrolle.com"><img src="https://img.shields.io/badge/by-Astrolle-FF6A3A?style=flat-square" alt="by Astrolle"></a>
  <a href="https://github.com/sqliteai/sqlite-vector"><img src="https://img.shields.io/badge/based_on-sqlite--vector_1.2.0-3F5AF3?style=flat-square" alt="based on sqlite-vector 1.2.0"></a>
  <a href="./LICENSE.md"><img src="https://img.shields.io/badge/license-Apache_2.0-11151C?style=flat-square" alt="Apache 2.0"></a>
  <img src="https://img.shields.io/badge/runs_on-iOS_·_Android_·_macOS_·_Linux_·_Windows_·_WASM-ffc226?style=flat-square" alt="Platforms">
</p>

<p align="center">
  <img src="docs/assets/orbit.jpg" alt="Star trails above Earth's night side, photographed from the International Space Station" width="720">
  <br>
  <sub>Star trails from the International Space Station, 2012. Photo: <a href="https://commons.wikimedia.org/wiki/File:International_Space_Station_star_trails_-_JSC2012E039800.jpg">NASA/Don Pettit</a>, public domain, via Wikimedia Commons.</sub>
</p>

<p align="center">
  <a href="#how-orbit-works"><strong>How it works</strong></a> ·
  <a href="#installation">Install</a> ·
  <a href="#benchmark">Benchmark</a> ·
  <a href="./API.md">API</a> ·
  <a href="https://astrolle.com">astrolle.com</a>
</p>

---

**Orbit is [SQLite-Vector](https://github.com/sqliteai/sqlite-vector)**, the vector search extension created by [SQLite AI](https://sqlite.ai), adopted and maintained by **Astrolle**. From here on we simply call it Orbit.

Orbit stores embeddings in ordinary SQLite tables and finds what is close in meaning, not just in spelling, inside the database your app already uses. No extra server, no index to rebuild, no data leaving the device.

## Why Orbit

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>Everything connected</h3>
      Vectors live as ordinary <code>BLOB</code> columns next to your clients, requests and tasks. One <code>JOIN</code> brings back the similar rows with all their context.
    </td>
    <td width="33%" valign="top">
      <h3>Ready the moment you are</h3>
      No preindexing, no hours of HNSW builds. Insert a row and it can be found. Change a vector and nothing needs to be rebuilt.
    </td>
    <td width="33%" valign="top">
      <h3>Your data stays yours</h3>
      Works offline, on device, in about 30 MB of memory. Privacy is the default, not a setting.
    </td>
  </tr>
</table>

### At a glance

* **No virtual tables required**: store vectors directly as `BLOB`s in ordinary tables
* **Fast**: optimized C with SIMD acceleration (NEON, SSE2, AVX2, AVX-512, RISC-V Vector)
* **TurboQuant**: SIMD 2-, 3- and 4-bit quantized scans with `qtype=TURBO`
* **Low memory footprint**: 30 MB of RAM by default, streamed or preloaded
* **Zero preindexing**: no long preprocessing or index-building phases
* **Works offline**: on-device, privacy-preserving AI workloads
* **Plug and play**: drops into existing SQLite workflows
* **Cross-platform**: iOS, Android, Windows, Linux, macOS and WASM

Orbit stores **Float32, Float16, BFloat16, Int8, UInt8 and 1-bit** vectors and scans them with **L2, squared L2, L1, cosine, dot product and Hamming** distances. It includes **TurboQuant**, a compact data-oblivious quantizer inspired by the Google Research paper [TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate](https://arxiv.org/abs/2504.19874): each vector becomes low-bit codes plus one scale value, scored straight from SIMD lookup tables without rebuilding the full vector.

| | Orbit | Traditional vector stores |
| --- | :---: | --- |
| Works with ordinary tables | ✅ | ❌ usually special virtual tables |
| No preindexing | ✅ | ❌ can take hours on large datasets |
| No external server | ✅ | ❌ Redis, FAISS, Weaviate… |
| Memory-efficient | ✅ | ❌ |
| TurboQuant low-bit scanning | ✅ | ❌ |
| Plain SQL | ✅ | ❌ complex joins and subqueries |
| Offline and edge ready | ✅ | ❌ |
| Cross-platform | ✅ | ❌ |

## How Orbit works

Four steps, all in SQL, all inside your database:

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF1EC','primaryBorderColor':'#FF6A3A','primaryTextColor':'#11151C','lineColor':'#FF6A3A','fontFamily':'Inter, Helvetica, Arial, sans-serif'}}}%%
flowchart LR
    A["📝 Your data<br/><sub>text, images, audio</sub>"] --> B["🧠 Embedding model<br/><sub>any provider</sub>"]
    B --> C["🗄️ BLOB column<br/><sub>ordinary SQLite table</sub>"]
    C --> D["⚙️ vector_init<br/><sub>type, dimension, distance</sub>"]
    D --> E["🗜️ vector_quantize<br/><sub>INT8 · UINT8 · 1BIT · TURBO</sub>"]
    E --> F["⚡ vector_quantize_scan<br/><sub>SIMD, streamed or preloaded</sub>"]
    Q["🔎 Query vector"] --> F
    F --> G["✅ Nearest rows<br/><sub>JOIN with your table</sub>"]
    classDef accent fill:#FF6A3A,stroke:#FF6A3A,color:#ffffff
    class F,G accent
```

A query does not leave SQLite. Orbit reads the compact quantized index, ranks it with SIMD kernels and hands back `rowid`s you join with your own table, so the answer arrives with all its context:

```mermaid
%%{init: {'theme':'base','themeVariables':{'actorBkg':'#FFF1EC','actorBorder':'#FF6A3A','actorTextColor':'#11151C','signalColor':'#11151C','noteBkgColor':'#FFF8E1','noteBorderColor':'#ffc226','fontFamily':'Inter, Helvetica, Arial, sans-serif'}}}%%
sequenceDiagram
    participant App as Your app
    participant SQL as SQLite
    participant O as Orbit
    App->>SQL: SELECT … JOIN vector_quantize_scan(…, query, 20)
    SQL->>O: scan the quantized index
    Note over O: 30 MB buffer by default<br/>or the whole index preloaded
    O-->>SQL: top 20 rowids + distances
    SQL-->>App: rows with labels, owners, dates
```

The same index can be deployed two ways. **Preloaded** keeps it in memory after `vector_quantize_preload()`; **streamed** walks it through a bounded buffer, which is what a device with less RAM than the index does:

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF1EC','primaryBorderColor':'#FF6A3A','primaryTextColor':'#11151C','lineColor':'#11151C','fontFamily':'Inter, Helvetica, Arial, sans-serif'}}}%%
flowchart TB
    I[("INT8 index<br/>740 MB for 1M × 768")]
    I -->|vector_quantize_preload| P["🚀 Preloaded<br/>740 MB in RAM · 37.6 ms/query"]
    I -->|max_memory=30MB| S["🪶 Streamed<br/>30 MB in RAM · 114.4 ms/query"]
    P --> R["Same results · recall@20 99.5%"]
    S --> R
    classDef accent fill:#FF6A3A,stroke:#FF6A3A,color:#ffffff
    class R accent
```

**25× less memory for 3× the latency**, with the same answers. Numbers from the [benchmark](#benchmark) below.

## Installation

### Pre-built Binaries

Download the appropriate pre-built binary for your platform from the official [Releases](https://github.com/sqliteai/sqlite-vector/releases) page:

- Linux: x86 and ARM
- macOS: x86 and ARM
- Windows: x86
- Android
- iOS

### Loading the Extension

```sql
-- In SQLite CLI
.load ./vector

-- In SQL
SELECT load_extension('./vector');
```

Or embed it directly into your application.

### WASM Version

You can download the WebAssembly (WASM) build of SQLite with Orbit enabled from: https://www.npmjs.com/package/@sqliteai/sqlite-wasm

## Example Usage

Run this SQL after loading Orbit. For application code, you can also bind a Float32 BLOB instead of calling `vector_as_f32`.

```sql
-- Create a regular SQLite table.
CREATE TABLE images (
  id INTEGER PRIMARY KEY,
  embedding BLOB, -- store Float32/UInt8/etc.
  label TEXT
);

-- Store vectors with the same number of dimensions.
INSERT INTO images (embedding, label) VALUES
  (vector_as_f32('[1, 0, 0, 0]'), 'cat'),
  (vector_as_f32('[0, 1, 0, 0]'), 'dog'),
  (vector_as_f32('[-1, 0, 0, 0]'), 'bird');

-- Initialize the vector column. The default distance function is L2.
-- To use a different metric, add distance=L1, distance=COSINE, distance=DOT,
-- distance=SQUARED_L2, or distance=HAMMING to the options.
SELECT vector_init('images', 'embedding', 'type=FLOAT32,dimension=4');

-- For unit-length embeddings, normalized=1 makes FLOAT32 cosine scans
-- compute 1 - dot instead of the full cosine, with the same results.
-- SELECT vector_init('images', 'embedding', 'type=FLOAT32,dimension=4,distance=COSINE,normalized=1');

SELECT vector_quantize('images', 'embedding');
-- For TurboQuant, replace the line above with:
-- SELECT vector_quantize('images', 'embedding', 'qtype=TURBO,qbits=4');

-- Optionally preload the quantized vectors in memory (for a 4x/5x speedup).
SELECT vector_quantize_preload('images', 'embedding');

-- Find the two nearest matches to the query vector.
-- With the default INT8/UINT8 quantization, distances are computed on the
-- quantized values (dog is about 179.6 here, not 1.41): use them to rank, not
-- as raw distances.
SELECT e.id, e.label, v.distance FROM images AS e
   JOIN vector_quantize_scan('images', 'embedding', vector_as_f32('[1, 0, 0, 0]'), 2) AS v
   ON e.id = v.rowid;

-- Streaming mode: omit k, then filter and limit the rows in SQL.
SELECT e.id, e.label, v.distance FROM images AS e
   JOIN vector_quantize_scan('images', 'embedding', vector_as_f32('[1, 0, 0, 0]')) AS v
   ON e.id = v.rowid
   WHERE e.label = 'cat'
   LIMIT 10;
```

## Benchmark

To add your machine to the table, one command — pass the CPU name and nothing else:

```bash
make benchmark HARDWARE="Apple M5 Pro"
```

It builds `test/benchmark.c` at `-O3` with the same per-translation-unit SIMD flags the
shipped extension uses, runs **k=20 over 1,000,000 vectors of dimension 768** with cosine
distance and 20 queries reporting the best, and prints two rows ready to paste, unedited,
into the table below.

Two things it does so a pasted row cannot be wrong. The backend is **appended by the
binary** from what the build actually selected, not typed by hand, so a row cannot claim
`AVX512` on a build that fell back to `SSE2`. And a run whose parameters differ from the
ones the table is built on **prints an explanation instead of rows**, because a row
measured on a different workload would sit in that table looking comparable without being
comparable.

That second guard exists because the parameters *are* adjustable, just not for this table:

```bash
make benchmark NVECS=100000 DIM=384 K=10 DISTANCE=l2
```

That run prints the mode table for whatever you asked for, and no paste-ready rows.

Common to every row: the database is **a file, never `:memory:`** — an in-memory database
puts the whole index in the process no matter how it is configured, which makes any memory
figure meaningless. Vectors are uniform random with a fixed seed, so two machines measure
the same data. The `INT8` index is **740 MB** on disk against 2930 MB of raw `FLOAT32`.
Recall is the overlap with the exact `FLOAT32` scan, the baseline everything is compared
against, 100% by definition; on the reference machine that scan takes **484 ms/query**,
because it reads 3 GB per query.

The two rows per machine are the two ways the same index gets deployed. *Preloaded* holds
it in the process after `vector_quantize_preload()`. *Streamed* walks it through a bounded
buffer set by `max_memory=30MB`, the default, and what a device with less RAM than the
index actually does. **Max memory** is measured, not the parameter echoed back: it is the
peak the extension and SQLite had allocated during the scan.

### Hardware

| Hardware | Vectors | Index | Max memory | ms/query | Mvec/s | Recall@20 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Apple M5 Pro - NEON | 1,000,000 | `INT8` preloaded | 740 MB | 37.6 | 26.6 | 99.5% |
| Apple M5 Pro - NEON | 1,000,000 | `INT8` streamed | 30 MB | 114.4 | 8.7 | 99.5% |

*Results from other CPUs welcome — run the command above and open a PR adding the two rows
it prints.*

The trade is **25x less memory for 3x the latency**, with recall untouched: both rows read
the same index, only how much of it is resident differs.

Two things the timings do not show. They are best-of-20, so the file is in the operating
system's page cache by then — that cache lives outside the process and is evicted under
pressure, so it is not in the memory column, but it is why the streamed row is not paying
for storage reads. On a device where the index genuinely does not fit in RAM, add
`index size / storage bandwidth` to the streamed number. And the preloaded row is almost
unaffected by where the database lives, because after the one-time preload the scan reads
the extension's own buffer and never goes back to SQLite.

Recall is repeated on every row on purpose: it depends on the data, not the hardware, so a
row that disagrees with the others is a sign that machine selected a different SIMD
backend than it should have.

### Choosing a mode

`INT8` is in the table above because it is the mode to reach for first. The others, same
machine, same data, all preloaded:

| Mode | Index | ms/query | vs exact | Recall@20 |
| --- | ---: | ---: | ---: | ---: |
| `FLOAT32` exact | 2930 MB | 484.4 | 1.0x | 100.0% |
| `UINT8` | 740 MB | 37.3 | 13.0x | 33.8% |
| `INT8` | 740 MB | 37.6 | 12.9x | 99.5% |
| `1BIT` | 99 MB | 2.5 | 195x | 10.0% |
| `TURBO2` | 195 MB | 48.0 | 10.1x | 45.2% |
| `TURBO4` | 378 MB | 151.5 | 3.2x | 81.8% |

**The data is uniform random**, the worst case for every quantizer: real embeddings have
structure quantization exploits, so recall on your own vectors will be higher, often much
higher. Read that column as a floor and a way to rank the modes, not as a prediction.

Three things are worth knowing before choosing.

**For cosine, use `INT8`, not `UINT8`.** Same size, same speed, 33.8% recall against 99.5%.
Unsigned quantization subtracts the dataset minimum before scaling, and cosine measures
angle, which that shift destroys. `UINT8` is right for L2, where a common translation
cancels. If you omit `qtype` the extension picks `UINT8` for non-negative data — correct
for L2, wrong for cosine — so set it explicitly when you use cosine.

**`1BIT` is a filter, not an answer.** 195x faster than exact and 30x smaller, at 10%
recall here. It earns its place as a first pass whose survivors you re-rank at full
precision.

**TurboQuant buys memory against `INT8`, not speed.** `TURBO4` is 3.2x faster than the
exact scan, so it is a real win over brute force — but `INT8` is 4x faster again at twice
the size, and `TURBO2` is both smaller and faster than `TURBO4` if 45% recall is enough.
TurboQuant's lookup scan is one table gather per row: at dimension 768 that is 384 gathers
into a 384 KB table per vector, already about one lookup per cycle, so its current storage
layout has no headroom left ([#57](https://github.com/sqliteai/sqlite-vector/issues/57)).
Reach for it when the memory budget is what binds.

## TurboQuant Benchmark and Recall

TurboQuant can be selected with `qtype=TURBO,qbits=N`, where `N` is `2`, `3`, or `4`. Shorthand aliases are also available: `TURBO2`, `TURBO3`, and `TURBO4`.

```sql
-- Highest recall TurboQuant mode currently recommended as the default
SELECT vector_quantize('images', 'embedding', 'qtype=TURBO,qbits=4');

-- Smaller edge-oriented representation
SELECT vector_quantize('images', 'embedding', 'qtype=TURBO2');
```

An earlier synthetic benchmark on this dataset reported speedups of 15x for 4-bit and 38x
for 2-bit against `vector_full_scan()`, with DOT distance and k=10. The [Benchmark](#benchmark)
section above measures the same shape with cosine and k=20 and lands lower — 3.2x for
4-bit, 10.2x for 2-bit — mostly because the distance kernels have since been rewritten,
which made the full-precision baseline it is compared against substantially faster. The
direction is the same: TurboQuant beats brute force, and `INT8` beats TurboQuant on speed
while costing twice the memory.

For comparison, the raw `FLOAT32` vectors alone are about **3.07 GB** for 1M x 768 before SQLite row/page overhead. TurboQuant 4-bit reduces the scan representation to about **13%** of that raw vector payload, TurboQuant 3-bit to about **10%**, and TurboQuant 2-bit to about **7%**. Actual resident memory depends on whether the database is in-memory or file-backed, SQLite cache settings, preloading, page cache behavior, and the host allocator.

The TurboQuant scan backend can be checked separately from the regular distance backend:

```sql
SELECT vector_backend(), vector_turboquant_backend();
```

For edge deployments, `vector_quantize_memory(table, column)` estimates the quantized scan representation. TurboQuant stores each row as `rowid + scale + packed_codes`, roughly `rows * (8 + 4 + ceil(dim * qbits / 8))` bytes before allocator and SQLite cache overhead. The synthetic benchmark in `test/benchmark_turboquant.c` also supports `PRELOAD=0` to compare the lower-RAM, non-preloaded path.

Real-dataset recall can be reproduced with `test/recall_turboquant_real.py`, which downloads Fashion-MNIST in the ANN-Benchmarks HDF5 format and compares TurboQuant against `vector_full_scan()` using L2 distance. Example run on macOS ARM64/NEON with 10,000 base vectors, 50 queries, and k=10:

| Mode | Quantized storage | Full scan / query | TurboQuant / query | Speedup | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TurboQuant 4-bit | 4.04 MB | 16.32 ms | 4.80 ms | 3.40x | 0.948 |
| TurboQuant 3-bit | 3.06 MB | 16.32 ms | 8.28 ms | 1.97x | 0.868 |
| TurboQuant 2-bit | 2.08 MB | 16.32 ms | 1.86 ms | 8.78x | 0.596 |

`qbits=4` is the recommended starting point when recall matters. `qbits=2` is useful for tighter edge memory budgets, but should be validated on the target embeddings because recall can drop significantly depending on the dataset.

### Swift Package

You can [add this repository as a package dependency to your Swift project](https://developer.apple.com/documentation/xcode/adding-package-dependencies-to-your-app#Add-a-package-dependency). After adding the package, you'll need to set up SQLite with extension loading by following steps 4 and 5 of [this guide](https://github.com/sqliteai/sqlite-extensions-guide/blob/main/platforms/ios.md#4-set-up-sqlite-with-extension-loading).

Here's an example of how to use the package:
```swift
import vector

...

var db: OpaquePointer?
sqlite3_open(":memory:", &db)
sqlite3_enable_load_extension(db, 1)
var errMsg: UnsafeMutablePointer<Int8>? = nil
sqlite3_load_extension(db, vector.path, nil, &errMsg)
var stmt: OpaquePointer?
sqlite3_prepare_v2(db, "SELECT vector_version()", -1, &stmt, nil)
defer { sqlite3_finalize(stmt) }
sqlite3_step(stmt)
log("vector_version(): \(String(cString: sqlite3_column_text(stmt, 0)))")
sqlite3_close(db)
```

### Android Package

Add the [following](https://central.sonatype.com/artifact/ai.sqlite/vector) to your Gradle dependencies:

```gradle
implementation 'ai.sqlite:vector:0.9.80'
```

Here's an example of how to use the package:
```java
SQLiteCustomExtension vectorExtension = new SQLiteCustomExtension(getApplicationInfo().nativeLibraryDir + "/vector", null);
SQLiteDatabaseConfiguration config = new SQLiteDatabaseConfiguration(
    getCacheDir().getPath() + "/vector_test.db",
    SQLiteDatabase.CREATE_IF_NECESSARY | SQLiteDatabase.OPEN_READWRITE,
    Collections.emptyList(),
    Collections.emptyList(),
    Collections.singletonList(vectorExtension)
);
SQLiteDatabase db = SQLiteDatabase.openDatabase(config, null, null);
```

**Note:** Additional settings and configuration are required for a complete setup. For full implementation details, see the [complete Android example](https://github.com/sqliteai/sqlite-extensions-guide/blob/main/examples/android/README.md).

### Python Package

Python developers can quickly get started using the ready-to-use `sqliteai-vector` package available on PyPI:

```bash
pip install sqliteai-vector
```

For usage details and examples, see the [Python package documentation](./packages/python/README.md).

### Flutter Package

Add the [sqlite_vector](https://pub.dev/packages/sqlite_vector) package to your project:

```bash
flutter pub add sqlite_vector  # Flutter projects
dart pub add sqlite_vector     # Dart projects
```

Usage with `sqlite3` package:
```dart
import 'package:sqlite3/sqlite3.dart';
import 'package:sqlite_vector/sqlite_vector.dart';

sqlite3.loadSqliteVectorExtension();
final db = sqlite3.openInMemory();
print(db.select('SELECT vector_version()'));
```

For a complete example, see the [Flutter example](https://github.com/sqliteai/sqlite-extensions-guide/blob/main/examples/flutter/README.md).

## Documentation

Extensive API documentation can be found in the [API page](./API.md).

More information about the quantization process can be found in the [QUANTIZATION document](./QUANTIZATION.md).

## Features

### Instant Vector Search – No Preindexing Required

Unlike other SQLite vector extensions that rely on complex indexing algorithms such as DiskANN, HNSW, or IVF, which often require **preprocessing steps that can take hours or even days**, Orbit works out of the box with your existing data. There’s **no need to preindex your vectors**—you can start performing fast, approximate or exact vector searches **immediately**.

This means:

* **No waiting time** before your app or service is usable
* **Zero-cost updates** – you can add, remove, or modify vectors on the fly without rebuilding any index
* **Works directly with BLOB columns** in ordinary SQLite tables – no special schema or virtual table required
* **Ideal for edge and mobile use cases**, where preprocessing large datasets is not practical or possible

By eliminating the need for heavyweight indexing, Orbit offers a **simpler, faster, and more developer-friendly** approach to embedding vector search in your applications.

### Supported Vector Types

You can store your vectors as `BLOB` columns in ordinary tables. Supported formats include:

* `float32` (4 bytes per element)
* `float16` (2 bytes per element)
* `bfloat16` (2 bytes per element)
* `int8` (1 byte per element)
* `uint8` (1 byte per element)
* `1bit` (1 bit per element)

Simply insert a vector as a binary blob into your table. No special table types or schemas are required.

A stored column is quantized separately with `vector_quantize(table, column, 'qtype=...')`,
which builds a compact index the scan reads instead of the raw vectors:

| `qtype` | Bytes per dimension | Notes |
| --- | ---: | --- |
| `UINT8` | 1 | Asymmetric. Correct for L2; see the [benchmark](#benchmark) before using it with cosine |
| `INT8` | 1 | Symmetric. The default choice for cosine |
| `1BIT` | 1/8 | Hamming only. A pre-filter to re-rank, not a final ranking |
| `TURBO2` / `TURBO3` / `TURBO4` | 1/4, 3/8, 1/2 | Lookup-table scan; smallest indexes, see [TurboQuant](#turboquant-benchmark-and-recall) |

Omitting `qtype` picks `UINT8` for non-negative data and `INT8` otherwise. `BIT` columns
are already binary, so `1BIT` is the only quantization they accept.


### Supported Distance Metrics

Optimized implementations available:

* **L2 Distance (Euclidean)**
* **Squared L2**
* **L1 Distance (Manhattan)**
* **Cosine Distance**
* **Dot Product**
* **Hamming Distance** (available only with 1bit vectors — `vector_init()` rejects it for any other type)

These are implemented in pure C and optimized for SIMD when available, ensuring maximum performance on modern CPUs and mobile devices.

If your embeddings are already unit length, say so with `normalized=1`: cosine on a
`FLOAT32` column then reduces to `1 - dot`, dropping two thirds of the arithmetic from the
inner loop for the same results. It is an assertion about your data, not a request — see
[API.md](API.md#vector_inittable-column-options).

---

# What Is Vector Search?

Vector search is the process of finding the closest match(es) to a given vector (a point in high-dimensional space) based on a similarity or distance metric. It is essential for AI and machine learning applications where data is often encoded into vector embeddings.

### Common Use Cases

* **Semantic Search**: find documents, emails, or messages similar to a query
* **Image Retrieval**: search for visually similar images
* **Recommendation Systems**: match users with products, videos, or music
* **Voice and Audio Search**: match voice queries or environmental sounds
* **Anomaly Detection**: find outliers in real-time sensor data
* **Robotics**: localize spatial features or behaviors using embedded observations

In the AI era, embeddings are everywhere – from language models like GPT to vision transformers. Storing and searching them efficiently is the foundation of intelligent applications.

## Perfect for Edge AI

Orbit is designed with the **Edge AI** use case in mind:

* Runs offline – no internet required
* Works on mobile devices – iOS/Android friendly
* Keeps data local – ideal for privacy-focused apps
* Extremely fast – real-time performance on device

You can deploy powerful similarity search capabilities right inside your app or embedded system – **no cloud needed**.

---

## Relationship with Astrolle and SQLite AI

- **[SQLite AI](https://sqlite.ai)** created the extension Orbit is built on, [sqliteai/sqlite-vector](https://github.com/sqliteai/sqlite-vector), and keeps maintaining it alongside the rest of its SQLite stack. Release binaries and packages (`sqliteai-vector`, `ai.sqlite:vector`, `sqlite_vector`) are still theirs.
- **Astrolle** maintains Orbit.
- Fixes that are not specific to Astrolle go upstream first, so both projects benefit.

## License

Licensed under the [Apache License 2.0](./LICENSE.md). The original extension is the work of SQLite AI and its contributors.

---

<p align="center">
  <a href="https://astrolle.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/astrolle-logo-light.svg">
      <img src="docs/assets/astrolle-logo-dark.svg" alt="Astrolle" height="28">
    </picture>
  </a>
  <br><br>
  <strong>Organize your company and automate the repetitive.</strong><br>
  <sub>Less work chasing you. More room to move forward.</sub>
  <br><br>
  <a href="mailto:hello@astrolle.com"><strong>Let's talk →</strong></a> ·
  <a href="https://astrolle.com">astrolle.com</a>
  <br>
  <sub>Medellín, COL · Miami, USA</sub>
</p>
