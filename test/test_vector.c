/*
 * test_vector.c
 * Comprehensive unit tests for the SQLite Vector extension.
 *
 * Compiled with -DSQLITE_CORE so sqlite3_vector_init links statically.
 * Usage: gcc -DSQLITE_CORE ... -o test_vector && ./test_vector
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>
#include <math.h>
#include <unistd.h>
#include "sqlite3.h"
#include "sqlite-vector.h"

/* ---------- Test infrastructure ---------- */

static int failures = 0;
static int passes   = 0;

#define ASSERT(cond, msg) do {                        \
    if (!(cond)) { printf("FAIL: %s\n", msg); failures++; } \
    else         { printf("PASS: %s\n", msg); passes++;    } \
} while (0)

/* Execute SQL that must succeed; returns SQLITE_OK or aborts the test. */
static int exec_sql(sqlite3 *db, const char *sql) {
    char *err = NULL;
    int rc = sqlite3_exec(db, sql, NULL, NULL, &err);
    if (rc != SQLITE_OK) {
        printf("  SQL error (%d): %s\n  Statement: %s\n", rc, err ? err : "unknown", sql);
        sqlite3_free(err);
    }
    return rc;
}

/* ---------- Helper: create, populate, and init a vector table ---------- */

/*
 * Sets up a table named `tbl` with columns (id INTEGER PRIMARY KEY, v BLOB),
 * inserts `n` vectors of the given type converted from JSON via vector_as_<type>(),
 * and calls vector_init() with the specified type, distance, and dimension.
 *
 * `vecs` is an array of JSON strings, e.g. "[1.0, 2.0, 3.0]".
 */
static int setup_table(sqlite3 *db, const char *tbl, const char *type,
                       const char *distance, int dim,
                       const char **vecs, int n) {
    char sql[2048];

    /* Create table */
    snprintf(sql, sizeof(sql), "CREATE TABLE \"%s\" (id INTEGER PRIMARY KEY, v BLOB);", tbl);
    if (exec_sql(db, sql) != SQLITE_OK) return -1;

    /* Insert vectors */
    for (int i = 0; i < n; i++) {
        snprintf(sql, sizeof(sql),
                 "INSERT INTO \"%s\" (id, v) VALUES (%d, vector_as_%s('%s'));",
                 tbl, i + 1, type, vecs[i]);
        if (exec_sql(db, sql) != SQLITE_OK) return -1;
    }

    /* vector_init */
    snprintf(sql, sizeof(sql),
             "SELECT vector_init('%s', 'v', 'type=%s,dimension=%d,distance=%s');",
             tbl, type, dim, distance);
    if (exec_sql(db, sql) != SQLITE_OK) return -1;

    return 0;
}

static int setup_f32_blob_table(sqlite3 *db, const char *tbl, const char *distance,
                                int dim, const float *rows, int n) {
    char sql[512];
    sqlite3_stmt *stmt = NULL;

    snprintf(sql, sizeof(sql), "CREATE TABLE \"%s\" (id INTEGER PRIMARY KEY, v BLOB);", tbl);
    if (exec_sql(db, sql) != SQLITE_OK) return -1;

    snprintf(sql, sizeof(sql), "INSERT INTO \"%s\" (id, v) VALUES (?1, ?2);", tbl);
    int rc = sqlite3_prepare_v2(db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) return -1;

    for (int i = 0; i < n; ++i) {
        sqlite3_reset(stmt);
        sqlite3_clear_bindings(stmt);
        sqlite3_bind_int(stmt, 1, i + 1);
        sqlite3_bind_blob(stmt, 2, rows + (size_t)i * dim, dim * (int)sizeof(float), SQLITE_STATIC);
        rc = sqlite3_step(stmt);
        if (rc != SQLITE_DONE) {
            sqlite3_finalize(stmt);
            return -1;
        }
    }
    sqlite3_finalize(stmt);

    snprintf(sql, sizeof(sql),
             "SELECT vector_init('%s', 'v', 'type=f32,dimension=%d,distance=%s');",
             tbl, dim, distance);
    return exec_sql(db, sql) == SQLITE_OK ? 0 : -1;
}

/* ---------- Callback helpers for querying results ---------- */

typedef struct {
    int    count;
    int    ids[64];
    double distances[64];
} scan_result;

static int scan_cb(void *ctx, int ncols, char **vals, char **names) {
    (void)names;
    scan_result *r = (scan_result *)ctx;
    if (r->count < 64 && ncols >= 2 && vals[1]) {
        r->ids[r->count] = vals[0] ? atoi(vals[0]) : 0;
        r->distances[r->count] = atof(vals[1]);
    }
    r->count++;
    return 0;
}

/* Like scan_cb but reads distance from column 0 (for queries where distance is first). */
static int scan_cb_col0(void *ctx, int ncols, char **vals, char **names) {
    (void)names;
    scan_result *r = (scan_result *)ctx;
    if (r->count < 64 && ncols >= 1 && vals[0]) {
        r->distances[r->count] = atof(vals[0]);
    }
    r->count++;
    return 0;
}

static int exec_scan_sql(sqlite3 *db, const char *sql, sqlite3_callback cb, void *ctx) {
    char *err = NULL;
    int rc = sqlite3_exec(db, sql, cb, ctx, &err);
    if (rc != SQLITE_OK) {
        printf("  SQL error (%d): %s\n  Statement: %s\n", rc, err ? err : "unknown", sql);
        sqlite3_free(err);
    }
    return rc;
}

static int exec_bound_scan_sql(sqlite3 *db, const char *sql, const float *query, int dim, scan_result *r) {
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) return rc;

    rc = sqlite3_bind_blob(stmt, 1, query, dim * (int)sizeof(float), SQLITE_STATIC);
    if (rc == SQLITE_OK) {
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            if (r->count < 64) {
                r->ids[r->count] = sqlite3_column_int(stmt, 0);
                r->distances[r->count] = sqlite3_column_double(stmt, 1);
            }
            r->count++;
        }
        if (rc == SQLITE_DONE) rc = SQLITE_OK;
    }

    int frc = sqlite3_finalize(stmt);
    return rc == SQLITE_OK ? frc : rc;
}

static int open_stmt_count(sqlite3 *db) {
    int count = 0;
    for (sqlite3_stmt *stmt = sqlite3_next_stmt(db, NULL); stmt; stmt = sqlite3_next_stmt(db, stmt)) {
        count++;
    }
    return count;
}

/* ---------- Test: basics ---------- */

static void test_basics(sqlite3 *db) {
    printf("\n=== Basics ===\n");

    /* vector_version() */
    {
        sqlite3_stmt *stmt;
        int rc = sqlite3_prepare_v2(db, "SELECT vector_version();", -1, &stmt, NULL);
        ASSERT(rc == SQLITE_OK, "vector_version() prepares");
        if (rc == SQLITE_OK) {
            rc = sqlite3_step(stmt);
            ASSERT(rc == SQLITE_ROW, "vector_version() returns a row");
            const char *v = (const char *)sqlite3_column_text(stmt, 0);
            ASSERT(v != NULL && strlen(v) > 0, "vector_version() returns non-empty text");
        }
        sqlite3_finalize(stmt);
    }

    /* vector_backend() */
    {
        sqlite3_stmt *stmt;
        int rc = sqlite3_prepare_v2(db, "SELECT vector_backend();", -1, &stmt, NULL);
        ASSERT(rc == SQLITE_OK, "vector_backend() prepares");
        if (rc == SQLITE_OK) {
            rc = sqlite3_step(stmt);
            ASSERT(rc == SQLITE_ROW, "vector_backend() returns a row");
            const char *v = (const char *)sqlite3_column_text(stmt, 0);
            ASSERT(v != NULL && strlen(v) > 0, "vector_backend() returns non-empty text");
        }
        sqlite3_finalize(stmt);
    }

    /* vector_turboquant_backend() */
    {
        sqlite3_stmt *stmt;
        int rc = sqlite3_prepare_v2(db, "SELECT vector_turboquant_backend();", -1, &stmt, NULL);
        ASSERT(rc == SQLITE_OK, "vector_turboquant_backend() prepares");
        if (rc == SQLITE_OK) {
            rc = sqlite3_step(stmt);
            ASSERT(rc == SQLITE_ROW, "vector_turboquant_backend() returns a row");
            const char *v = (const char *)sqlite3_column_text(stmt, 0);
            ASSERT(v != NULL && strlen(v) > 0, "vector_turboquant_backend() returns non-empty text");
        }
        sqlite3_finalize(stmt);
    }
}

/* ---------- Test: vector_full_scan for a given (type, distance) pair ---------- */

static void test_full_scan(sqlite3 *db, const char *type, const char *distance,
                           int dim, const char **vecs, int nvecs,
                           const char *query_vec) {
    char tbl[64], sql[1024], msg[256];
    snprintf(tbl, sizeof(tbl), "tfs_%s_%s", type, distance);

    /* lowercase table name for uniqueness */
    for (char *p = tbl; *p; p++) if (*p >= 'A' && *p <= 'Z') *p += 32;

    if (setup_table(db, tbl, type, distance, dim, vecs, nvecs) != 0) {
        snprintf(msg, sizeof(msg), "full_scan setup %s/%s", type, distance);
        ASSERT(0, msg);
        return;
    }

    /* DOT distance returns negative dot product, so skip non-negative checks */
    int is_dot = (strcasecmp(distance, "DOT") == 0);

    /* Top-k mode (k=3) */
    {
        scan_result r = {0};
        snprintf(sql, sizeof(sql),
                 "SELECT id, distance FROM vector_full_scan('%s', 'v', vector_as_%s('%s'), 3);",
                 tbl, type, query_vec);
        char *err = NULL;
        int rc = sqlite3_exec(db, sql, scan_cb, &r, &err);
        snprintf(msg, sizeof(msg), "full_scan top-k executes (%s/%s)", type, distance);
        ASSERT(rc == SQLITE_OK, msg);
        if (err) { printf("  err: %s\n", err); sqlite3_free(err); }

        snprintf(msg, sizeof(msg), "full_scan top-k returns 3 rows (%s/%s)", type, distance);
        ASSERT(r.count == 3, msg);

        /* Distances should be non-negative (DOT returns negative dot product, so skip) */
        if (!is_dot) {
            int all_non_neg = 1;
            for (int i = 0; i < r.count; i++) {
                if (r.distances[i] < 0) all_non_neg = 0;
            }
            snprintf(msg, sizeof(msg), "full_scan top-k distances >= 0 (%s/%s)", type, distance);
            ASSERT(all_non_neg, msg);
        }

        /* Distances should be sorted ascending */
        int sorted = 1;
        for (int i = 1; i < r.count; i++) {
            if (r.distances[i] < r.distances[i - 1]) sorted = 0;
        }
        snprintf(msg, sizeof(msg), "full_scan top-k distances sorted (%s/%s)", type, distance);
        ASSERT(sorted, msg);
    }

    /* Streaming mode (no k, use LIMIT) */
    {
        scan_result r = {0};
        snprintf(sql, sizeof(sql),
                 "SELECT id, distance FROM vector_full_scan('%s', 'v', vector_as_%s('%s')) LIMIT 5;",
                 tbl, type, query_vec);
        char *err = NULL;
        int rc = sqlite3_exec(db, sql, scan_cb, &r, &err);
        snprintf(msg, sizeof(msg), "full_scan stream executes (%s/%s)", type, distance);
        ASSERT(rc == SQLITE_OK, msg);
        if (err) { printf("  err: %s\n", err); sqlite3_free(err); }

        snprintf(msg, sizeof(msg), "full_scan stream returns rows (%s/%s)", type, distance);
        ASSERT(r.count > 0, msg);

        if (!is_dot) {
            int all_non_neg = 1;
            for (int i = 0; i < r.count; i++) {
                if (r.distances[i] < 0) all_non_neg = 0;
            }
            snprintf(msg, sizeof(msg), "full_scan stream distances >= 0 (%s/%s)", type, distance);
            ASSERT(all_non_neg, msg);
        }
    }
}

/* ---------- Test: vector_quantize_scan for a given (type, qtype) pair ---------- */

static void test_quantize_scan(sqlite3 *db, const char *type, const char *qtype,
                               int dim, const char **vecs, int nvecs,
                               const char *query_vec) {
    char tbl[64], sql[1024], msg[256];
    snprintf(tbl, sizeof(tbl), "tqs_%s_%s", type, qtype);

    for (char *p = tbl; *p; p++) if (*p >= 'A' && *p <= 'Z') *p += 32;

    /* Use L2 distance (or HAMMING for BIT) */
    const char *distance = (strcasecmp(type, "BIT") == 0) ? "HAMMING" : "L2";

    if (setup_table(db, tbl, type, distance, dim, vecs, nvecs) != 0) {
        snprintf(msg, sizeof(msg), "quantize_scan setup %s/%s", type, qtype);
        ASSERT(0, msg);
        return;
    }

    /* vector_quantize */
    snprintf(sql, sizeof(sql),
             "SELECT vector_quantize('%s', 'v', 'qtype=%s');", tbl, qtype);
    if (exec_sql(db, sql) != SQLITE_OK) {
        snprintf(msg, sizeof(msg), "vector_quantize %s/%s", type, qtype);
        ASSERT(0, msg);
        return;
    }

    /* Top-k mode */
    {
        scan_result r = {0};
        snprintf(sql, sizeof(sql),
                 "SELECT id, distance FROM vector_quantize_scan('%s', 'v', vector_as_%s('%s'), 3);",
                 tbl, type, query_vec);
        char *err = NULL;
        int rc = sqlite3_exec(db, sql, scan_cb, &r, &err);
        snprintf(msg, sizeof(msg), "quantize_scan top-k executes (%s/%s)", type, qtype);
        ASSERT(rc == SQLITE_OK, msg);
        if (err) { printf("  err: %s\n", err); sqlite3_free(err); }

        snprintf(msg, sizeof(msg), "quantize_scan top-k returns rows (%s/%s)", type, qtype);
        ASSERT(r.count > 0, msg);
    }

    /* Streaming mode */
    {
        scan_result r = {0};
        snprintf(sql, sizeof(sql),
                 "SELECT id, distance FROM vector_quantize_scan('%s', 'v', vector_as_%s('%s')) LIMIT 5;",
                 tbl, type, query_vec);
        char *err = NULL;
        int rc = sqlite3_exec(db, sql, scan_cb, &r, &err);
        snprintf(msg, sizeof(msg), "quantize_scan stream executes (%s/%s)", type, qtype);
        ASSERT(rc == SQLITE_OK, msg);
        if (err) { printf("  err: %s\n", err); sqlite3_free(err); }

        snprintf(msg, sizeof(msg), "quantize_scan stream returns rows (%s/%s)", type, qtype);
        ASSERT(r.count > 0, msg);
    }
}

static void test_turboquant(sqlite3 *db) {
    printf("\n=== TurboQuant ===\n");

    char primary_tbl[64] = "tq_f32_DOT_4";
    const char *tbl = primary_tbl;
    const int dim = 16;
    const char *vecs[] = {
        "[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]",
        "[-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0]",
        "[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]",
        "[0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1]",
        "[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]",
        "[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]",
        "[2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]",
        "[0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0]"
    };
    const char *query = "[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]";
    char sql[1024];

    ASSERT(open_stmt_count(db) == 0, "no open statements before TurboQuant test");

    const char *distances[] = {"DOT", "COSINE", "L2", "SQUARED_L2"};
    const int bits_values[] = {2, 3, 4};
    for (int d = 0; d < 4; ++d) {
        for (int b = 0; b < 3; ++b) {
            int bits = bits_values[b];
            char tname[64];
            char msg[160];
            snprintf(tname, sizeof(tname), "tq_f32_%s_%d", distances[d], bits);
            if (setup_table(db, tname, "f32", distances[d], dim, vecs, 8) != 0) {
                snprintf(msg, sizeof(msg), "TurboQuant setup %s qbits=%d", distances[d], bits);
                ASSERT(0, msg);
                return;
            }

            snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s', 'v', 'qtype=TURBO,qbits=%d,max_memory=96');", tname, bits);
            snprintf(msg, sizeof(msg), "vector_quantize TurboQuant %s qbits=%d executes", distances[d], bits);
            ASSERT(exec_sql(db, sql) == SQLITE_OK, msg);

            {
                sqlite3_stmt *stmt = NULL;
                snprintf(sql, sizeof(sql), "SELECT vector_quantize_memory('%s', 'v');", tname);
                int rc = sqlite3_prepare_v2(db, sql, -1, &stmt, NULL);
                ASSERT(rc == SQLITE_OK, "TurboQuant memory prepares");
                if (rc == SQLITE_OK && sqlite3_step(stmt) == SQLITE_ROW) {
                    sqlite3_int64 bytes = sqlite3_column_int64(stmt, 0);
                    sqlite3_int64 expected = (sqlite3_int64)8 * (sqlite3_int64)(sizeof(int64_t) + sizeof(float) + ((dim * bits + 7) / 8));
                    snprintf(msg, sizeof(msg), "TurboQuant qbits=%d uses expected compact storage", bits);
                    ASSERT(bytes == expected, msg);
                } else {
                    ASSERT(0, "TurboQuant memory returns a row");
                }
                sqlite3_finalize(stmt);
            }

            scan_result exact = {0};
            snprintf(sql, sizeof(sql),
                     "SELECT id, distance FROM vector_full_scan('%s', 'v', vector_as_f32('%s'), 1);",
                     tname, query);
            snprintf(msg, sizeof(msg), "TurboQuant exact top-1 executes %s qbits=%d", distances[d], bits);
            ASSERT(sqlite3_exec(db, sql, scan_cb, &exact, NULL) == SQLITE_OK, msg);

            scan_result approx = {0};
            snprintf(sql, sizeof(sql),
                     "SELECT id, distance FROM vector_quantize_scan('%s', 'v', vector_as_f32('%s'), 1);",
                     tname, query);
            snprintf(msg, sizeof(msg), "TurboQuant top-1 executes %s qbits=%d", distances[d], bits);
            ASSERT(sqlite3_exec(db, sql, scan_cb, &approx, NULL) == SQLITE_OK, msg);
            snprintf(msg, sizeof(msg), "TurboQuant top-1 matches full scan %s qbits=%d", distances[d], bits);
            ASSERT(exact.count == 1 && approx.count == 1 && exact.ids[0] == approx.ids[0], msg);
            if (strcmp(distances[d], "DOT") == 0) {
                ASSERT(approx.distances[0] < 0.0, "TurboQuant DOT distance uses negative score convention");
            }

            if (strcmp(distances[d], "DOT") == 0 && bits == 4) {
                snprintf(primary_tbl, sizeof(primary_tbl), "%s", tname);
                tbl = primary_tbl;
                snprintf(sql, sizeof(sql), "SELECT vector_quantize_preload('%s', 'v');", tbl);
                ASSERT(exec_sql(db, sql) == SQLITE_OK, "TurboQuant preload executes");

                memset(&approx, 0, sizeof(approx));
                snprintf(sql, sizeof(sql),
                         "SELECT id, distance FROM vector_quantize_scan('%s', 'v', vector_as_f32('%s'), 3);",
                         tbl, query);
                ASSERT(exec_scan_sql(db, sql, scan_cb, &approx) == SQLITE_OK, "preloaded TurboQuant top-k executes");
                ASSERT(approx.count == 3, "preloaded TurboQuant returns k rows");

                scan_result streamed = {0};
                snprintf(sql, sizeof(sql),
                         "SELECT id, distance FROM vector_quantize_scan('%s', 'v', vector_as_f32('%s')) ORDER BY distance LIMIT 3;",
                         tbl, query);
                ASSERT(exec_scan_sql(db, sql, scan_cb, &streamed) == SQLITE_OK, "TurboQuant streaming scan executes");
                ASSERT(streamed.count == 3, "TurboQuant streaming scan returns rows");
            }
        }
    }

    snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s', 'v', 'qtype=TURBO2');", tbl);
    ASSERT(exec_sql(db, sql) == SQLITE_OK, "vector_quantize qtype=TURBO2 executes");

    snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s', 'v', 'qtype=TURBO,qbits=5');", tbl);
    {
        char *err = NULL;
        int rc = sqlite3_exec(db, sql, NULL, NULL, &err);
        ASSERT(rc != SQLITE_OK, "TurboQuant rejects unsupported qbits");
        sqlite3_free(err);
    }

    {
        const char *wr = "tq_without_rowid";
        snprintf(sql, sizeof(sql), "CREATE TABLE \"%s\" (id INTEGER PRIMARY KEY, v BLOB) WITHOUT ROWID;", wr);
        ASSERT(exec_sql(db, sql) == SQLITE_OK, "TurboQuant WITHOUT ROWID table creates");
        for (int i = 0; i < 8; ++i) {
            snprintf(sql, sizeof(sql), "INSERT INTO \"%s\" (id, v) VALUES (%d, vector_as_f32('%s'));", wr, i + 1, vecs[i]);
            ASSERT(exec_sql(db, sql) == SQLITE_OK, "TurboQuant WITHOUT ROWID insert");
        }
        snprintf(sql, sizeof(sql), "SELECT vector_init('%s', 'v', 'type=f32,dimension=%d,distance=DOT');", wr, dim);
        ASSERT(exec_sql(db, sql) == SQLITE_OK, "TurboQuant WITHOUT ROWID vector_init");
        snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s', 'v', 'qtype=TURBO,qbits=2');", wr);
        ASSERT(exec_sql(db, sql) == SQLITE_OK, "TurboQuant WITHOUT ROWID quantize");
        scan_result wr_result = {0};
        snprintf(sql, sizeof(sql), "SELECT id, distance FROM vector_quantize_scan('%s', 'v', vector_as_f32('%s'), 1);", wr, query);
        ASSERT(sqlite3_exec(db, sql, scan_cb, &wr_result, NULL) == SQLITE_OK, "TurboQuant WITHOUT ROWID scan");
        ASSERT(wr_result.count == 1 && wr_result.ids[0] == 1, "TurboQuant WITHOUT ROWID top-1");
    }

    {
        const char *corrupt = "tq_corrupt";
        if (setup_table(db, corrupt, "f32", "DOT", dim, vecs, 8) == 0) {
            snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s', 'v', 'qtype=TURBO,qbits=4,max_memory=0');", corrupt);
            ASSERT(exec_sql(db, sql) == SQLITE_OK, "TurboQuant corrupt-fixture quantize");
            snprintf(sql, sizeof(sql), "UPDATE \"vector0_%s_v\" SET data = substr(data, 1, 3) WHERE rowid = (SELECT rowid FROM \"vector0_%s_v\" LIMIT 1);", corrupt, corrupt);
            ASSERT(exec_sql(db, sql) == SQLITE_OK, "TurboQuant corrupt-fixture truncates blob");
            snprintf(sql, sizeof(sql), "SELECT id, distance FROM vector_quantize_scan('%s', 'v', vector_as_f32('%s'), 1);", corrupt, query);
            char *err = NULL;
            int rc = sqlite3_exec(db, sql, NULL, NULL, &err);
            ASSERT(rc != SQLITE_OK, "TurboQuant rejects undersized quant blob");
            sqlite3_free(err);
        } else {
            ASSERT(0, "TurboQuant corrupt-fixture setup");
        }
    }

    ASSERT(open_stmt_count(db) == 0, "no open statements after TurboQuant test");
}

static void test_turboquant_edge_dimensions(sqlite3 *db) {
    printf("\n=== TurboQuant Edge Dimensions ===\n");

    sqlite3 *edge_db = NULL;
    char *errmsg = NULL;
    int rc = sqlite3_open(":memory:", &edge_db);
    ASSERT(rc == SQLITE_OK, "TurboQuant edge-dimension database opens");
    if (rc != SQLITE_OK) return;
    ASSERT(sqlite3_vector_init(edge_db, &errmsg, NULL) == SQLITE_OK, "TurboQuant edge-dimension extension init");
    sqlite3_free(errmsg);
    db = edge_db;

    const int dims[] = {1, 3, 7, 15, 17, 769};
    const int bits_values[] = {2, 3, 4};
    const char *distances[] = {"DOT", "COSINE", "L2", "SQUARED_L2"};
    const int nrows = 4;
    char sql[512];
    char msg[192];

    ASSERT(open_stmt_count(db) == 0, "no open statements before TurboQuant edge-dimension test");

    for (int di = 0; di < (int)(sizeof(dims) / sizeof(dims[0])); ++di) {
        int dim = dims[di];
        float *rows = (float *)sqlite3_malloc64((sqlite3_uint64)nrows * (sqlite3_uint64)dim * sizeof(float));
        if (!rows) {
            ASSERT(0, "TurboQuant edge-dimension fixture allocates rows");
            sqlite3_close(edge_db);
            return;
        }

        for (int j = 0; j < dim; ++j) {
            rows[j] = 1.0f;
            rows[dim + j] = -1.0f;
            rows[2 * dim + j] = 0.0f;
            rows[3 * dim + j] = 0.0f;
        }
        rows[3 * dim + (dim > 1 ? dim - 1 : 0)] = dim > 1 ? 1.0f : -0.5f;

        for (int d = 0; d < 4; ++d) {
            for (int b = 0; b < 3; ++b) {
                int bits = bits_values[b];
                char tname[80];
                snprintf(tname, sizeof(tname), "tq_edge_%s_%d_%d", distances[d], dim, bits);

                if (setup_f32_blob_table(db, tname, distances[d], dim, rows, nrows) != 0) {
                    snprintf(msg, sizeof(msg), "TurboQuant edge setup %s dim=%d qbits=%d", distances[d], dim, bits);
                    ASSERT(0, msg);
                    sqlite3_free(rows);
                    sqlite3_close(edge_db);
                    return;
                }

                snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s', 'v', 'qtype=TURBO,qbits=%d,max_memory=0');", tname, bits);
                snprintf(msg, sizeof(msg), "TurboQuant edge quantize %s dim=%d qbits=%d", distances[d], dim, bits);
                ASSERT(exec_sql(db, sql) == SQLITE_OK, msg);

                scan_result exact = {0};
                snprintf(sql, sizeof(sql), "SELECT id, distance FROM vector_full_scan('%s', 'v', ?1, 1);", tname);
                snprintf(msg, sizeof(msg), "TurboQuant edge exact scan %s dim=%d qbits=%d", distances[d], dim, bits);
                ASSERT(exec_bound_scan_sql(db, sql, rows, dim, &exact) == SQLITE_OK, msg);
                snprintf(msg, sizeof(msg), "TurboQuant edge exact returns one row %s dim=%d qbits=%d", distances[d], dim, bits);
                ASSERT(exact.count == 1, msg);

                scan_result approx = {0};
                snprintf(sql, sizeof(sql), "SELECT id, distance FROM vector_quantize_scan('%s', 'v', ?1, 1);", tname);
                snprintf(msg, sizeof(msg), "TurboQuant edge scan %s dim=%d qbits=%d", distances[d], dim, bits);
                ASSERT(exec_bound_scan_sql(db, sql, rows, dim, &approx) == SQLITE_OK, msg);

                snprintf(msg, sizeof(msg), "TurboQuant edge scan returns one row %s dim=%d qbits=%d", distances[d], dim, bits);
                ASSERT(approx.count == 1 && approx.ids[0] >= 1 && approx.ids[0] <= nrows, msg);

                scan_result streamed = {0};
                snprintf(sql, sizeof(sql), "SELECT id, distance FROM vector_quantize_scan('%s', 'v', ?1) LIMIT 2;", tname);
                snprintf(msg, sizeof(msg), "TurboQuant edge streaming scan %s dim=%d qbits=%d", distances[d], dim, bits);
                ASSERT(exec_bound_scan_sql(db, sql, rows, dim, &streamed) == SQLITE_OK, msg);
                snprintf(msg, sizeof(msg), "TurboQuant edge streaming returns rows %s dim=%d qbits=%d", distances[d], dim, bits);
                ASSERT(streamed.count == 2, msg);
            }
        }

        sqlite3_free(rows);
    }

    ASSERT(open_stmt_count(db) == 0, "no open statements after TurboQuant edge-dimension test");
    sqlite3_close(edge_db);
}

static void test_turboquant_reopen(void) {
    printf("\n=== TurboQuant Reopen ===\n");

    char path[256];
    snprintf(path, sizeof(path), "/tmp/sqlite_vector_turboquant_%ld.db", (long)getpid());
    unlink(path);

    const char *vecs[] = {
        "[1, 1, 1, 1, 0, 0, 0, 0]",
        "[0, 0, 0, 0, 1, 1, 1, 1]",
        "[-1, -1, -1, -1, 0, 0, 0, 0]"
    };
    const char *query = "[1, 1, 1, 1, 0, 0, 0, 0]";
    const char *tbl = "tq_reopen";
    char sql[1024];
    sqlite3 *db = NULL;
    char *errmsg = NULL;

    int rc = sqlite3_open(path, &db);
    ASSERT(rc == SQLITE_OK, "TurboQuant reopen database opens");
    ASSERT(sqlite3_vector_init(db, &errmsg, NULL) == SQLITE_OK, "TurboQuant reopen extension init");
    if (setup_table(db, tbl, "f32", "DOT", 8, vecs, 3) == 0) {
        snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s', 'v', 'qtype=TURBO,qbits=2,max_memory=0');", tbl);
        ASSERT(exec_sql(db, sql) == SQLITE_OK, "TurboQuant reopen quantize");
    } else {
        ASSERT(0, "TurboQuant reopen setup");
    }
    ASSERT(open_stmt_count(db) == 0, "TurboQuant reopen no open statements before close");
    sqlite3_close(db);
    db = NULL;

    rc = sqlite3_open(path, &db);
    ASSERT(rc == SQLITE_OK, "TurboQuant reopen database reopens");
    errmsg = NULL;
    ASSERT(sqlite3_vector_init(db, &errmsg, NULL) == SQLITE_OK, "TurboQuant reopen extension re-init");
    snprintf(sql, sizeof(sql), "SELECT vector_init('%s', 'v', 'type=f32,dimension=8,distance=DOT');", tbl);
    ASSERT(exec_sql(db, sql) == SQLITE_OK, "TurboQuant reopen vector_init reloads metadata");

    scan_result r = {0};
    snprintf(sql, sizeof(sql), "SELECT id, distance FROM vector_quantize_scan('%s', 'v', vector_as_f32('%s'), 1);", tbl, query);
    ASSERT(sqlite3_exec(db, sql, scan_cb, &r, NULL) == SQLITE_OK, "TurboQuant reopen scan executes");
    ASSERT(r.count == 1 && r.ids[0] == 1, "TurboQuant reopen top-1");
    ASSERT(open_stmt_count(db) == 0, "TurboQuant reopen no open statements after scan");

    sqlite3_close(db);
    unlink(path);
}

/* ---------- Test vectors ---------- */

/* 4-dimensional float vectors for numeric types */
static const char *float_vecs[] = {
    "[1.0, 0.0, 0.0, 0.0]",
    "[0.0, 1.0, 0.0, 0.0]",
    "[0.0, 0.0, 1.0, 0.0]",
    "[0.0, 0.0, 0.0, 1.0]",
    "[1.0, 1.0, 0.0, 0.0]",
    "[0.0, 1.0, 1.0, 0.0]",
    "[0.0, 0.0, 1.0, 1.0]",
    "[1.0, 1.0, 1.0, 0.0]",
    "[0.0, 1.0, 1.0, 1.0]",
    "[1.0, 1.0, 1.0, 1.0]",
};
static const int float_nvecs = 10;
static const char *float_query = "[0.5, 0.5, 0.5, 0.5]";

/* Integer vectors (0-255 range for U8, -128..127 for I8) */
static const char *int_vecs[] = {
    "[10, 0, 0, 0]",
    "[0, 10, 0, 0]",
    "[0, 0, 10, 0]",
    "[0, 0, 0, 10]",
    "[10, 10, 0, 0]",
    "[0, 10, 10, 0]",
    "[0, 0, 10, 10]",
    "[10, 10, 10, 0]",
    "[0, 10, 10, 10]",
    "[10, 10, 10, 10]",
};
static const int int_nvecs = 10;
static const char *int_query = "[5, 5, 5, 5]";

/* 8-dimensional BIT vectors (0 or 1 values) */
static const char *bit_vecs[] = {
    "[1, 0, 0, 0, 0, 0, 0, 0]",
    "[0, 1, 0, 0, 0, 0, 0, 0]",
    "[0, 0, 1, 0, 0, 0, 0, 0]",
    "[0, 0, 0, 1, 0, 0, 0, 0]",
    "[1, 1, 0, 0, 0, 0, 0, 0]",
    "[0, 1, 1, 0, 0, 0, 0, 0]",
    "[0, 0, 1, 1, 0, 0, 0, 0]",
    "[1, 1, 1, 0, 0, 0, 0, 0]",
    "[0, 1, 1, 1, 0, 0, 0, 0]",
    "[1, 1, 1, 1, 0, 0, 0, 0]",
};
static const int bit_nvecs = 10;
static const char *bit_query = "[1, 0, 1, 0, 1, 0, 1, 0]";

/* ---------- Test: distance function values ---------- */

typedef struct {
    const char *distance_name;
    double eps_f32;
    double eps_f16;
    double eps_bf16;
    double expected[10];
} expected_distance_case;

static const char *distance_vecs[] = {
    "[1.0, 2.0, 0.0, -1.0]",
    "[0.5, -1.5, 2.0, 1.0]",
    "[-2.0, 0.0, 1.0, 0.5]",
    "[3.0, 1.0, -1.0, 2.0]",
    "[-0.5, 2.5, 1.5, -2.0]",
    "[1.5, 1.5, 1.5, 1.5]",
    "[-1.0, -2.0, 0.5, 3.0]",
    "[2.0, -0.5, -2.5, 0.0]",
    "[0.0, 3.0, -1.0, -1.5]",
    "[-1.5, 0.5, 2.5, -0.5]"
};
static const int distance_nvecs = 10;
static const char *distance_query = "[0.75, -0.25, 1.25, -0.75]";
static const char *distance_int_vecs[] = {
    "[10, 2, 0, 7]",
    "[3, 14, 9, 1]",
    "[20, 5, 4, 12]",
    "[8, 8, 8, 8]",
    "[1, 0, 15, 6]",
    "[12, 18, 2, 4]",
    "[6, 3, 11, 19]",
    "[16, 7, 13, 5]",
    "[4, 20, 1, 10]",
    "[9, 11, 6, 14]"
};
static const int distance_int_nvecs = 10;
static const char *distance_int_query = "[7, 9, 5, 11]";

static double eps_for_type(const expected_distance_case *tc, const char *vtype) {
    if (strcasecmp(vtype, "f16") == 0) return tc->eps_f16;
    if (strcasecmp(vtype, "bf16") == 0) return tc->eps_bf16;
    return tc->eps_f32;
}

static void test_one_distance_case(sqlite3 *db, const char *vtype, const expected_distance_case *tc) {
    char tbl[64];
    char sql[1024];
    char msg[256];
    double eps = eps_for_type(tc, vtype);

    snprintf(tbl, sizeof(tbl), "tdist_%s_%s", tc->distance_name, vtype);
    for (char *p = tbl; *p; p++) if (*p >= 'A' && *p <= 'Z') *p += 32;

    if (setup_table(db, tbl, vtype, tc->distance_name, 4, distance_vecs, distance_nvecs) != 0) {
        snprintf(msg, sizeof(msg), "%s/%s distance setup", vtype, tc->distance_name);
        ASSERT(0, msg);
        return;
    }

    scan_result r = {0};
    snprintf(sql, sizeof(sql),
             "SELECT id, distance FROM vector_full_scan('%s', 'v', vector_as_%s('%s')) ORDER BY id;",
             tbl, vtype, distance_query);
    char *err = NULL;
    int rc = sqlite3_exec(db, sql, scan_cb, &r, &err);
    snprintf(msg, sizeof(msg), "%s/%s distance query executes", vtype, tc->distance_name);
    ASSERT(rc == SQLITE_OK, msg);
    if (err) { printf("  err: %s\n", err); sqlite3_free(err); }
    if (rc != SQLITE_OK) return;

    snprintf(msg, sizeof(msg), "%s/%s distance query returns all rows", vtype, tc->distance_name);
    ASSERT(r.count == distance_nvecs, msg);
    if (r.count != distance_nvecs) return;

    for (int i = 0; i < distance_nvecs; i++) {
        int id_ok = (r.ids[i] == (i + 1));
        snprintf(msg, sizeof(msg), "%s/%s row id matches expected (row %d)",
                 vtype, tc->distance_name, i + 1);
        ASSERT(id_ok, msg);

        double diff = fabs(r.distances[i] - tc->expected[i]);
        int within_eps = diff <= eps;
        snprintf(msg, sizeof(msg), "%s/%s distance within epsilon (id=%d, diff=%.8g, eps=%.3g)",
                 vtype, tc->distance_name, i + 1, diff, eps);
        ASSERT(within_eps, msg);
    }
}

static void test_distance_functions_float(sqlite3 *db) {
    const expected_distance_case cases[] = {
        {
            .distance_name = "L2",
            .eps_f32 = 1e-6,
            .eps_f16 = 1e-2,
            .eps_bf16 = 5e-2,
            .expected = {
                2.598076211353316,
                2.291287847477920,
                3.041381265149110,
                4.387482193696061,
                3.278719262151000,
                2.958039891549808,
                4.555216789572150,
                4.031128874149275,
                4.092676385936225,
                2.692582403567252
            }
        },
        {
            .distance_name = "SQUARED_L2",
            .eps_f32 = 1e-6,
            .eps_f16 = 5e-2,
            .eps_bf16 = 2e-1,
            .expected = {6.75, 5.25, 9.25, 19.25, 10.75, 8.75, 20.75, 16.25, 16.75, 7.25}
        },
        {
            .distance_name = "COSINE",
            .eps_f32 = 1e-5,
            .eps_f16 = 1e-2,
            .eps_bf16 = 5e-2,
            .expected = {
                0.753817018041334,
                0.449518117436820,
                1.164487923739942,
                1.116774841624228,
                0.598909685625288,
                0.698488655422236,
                1.299521148936577,
                1.279145263119541,
                1.150755672288882,
                0.547732983133355
            }
        },
        {
            .distance_name = "DOT",
            .eps_f32 = 1e-6,
            .eps_f16 = 1e-2,
            .eps_bf16 = 5e-2,
            .expected = {-1.0, -2.5, 0.625, 0.75, -2.375, -1.5, 1.875, 1.5, 0.875, -2.25}
        },
        {
            .distance_name = "L1",
            .eps_f32 = 1e-6,
            .eps_f16 = 1e-2,
            .eps_bf16 = 5e-2,
            .expected = {4.0, 4.0, 4.5, 8.5, 5.5, 5.0, 8.0, 6.0, 7.0, 4.5}
        }
    };
    const int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
    const char *types[] = {"f32", "f16", "bf16"};

    for (int t = 0; t < 3; t++) {
        for (int i = 0; i < ncases; i++) {
            test_one_distance_case(db, types[t], &cases[i]);
        }
    }
}

typedef struct {
    const char *distance_name;
    double eps_i8;
    double eps_u8;
    double expected[10];
} expected_int_distance_case;

static double eps_for_int_type(const expected_int_distance_case *tc, const char *vtype) {
    if (strcasecmp(vtype, "i8") == 0) return tc->eps_i8;
    return tc->eps_u8;
}

static void test_one_int_distance_case(sqlite3 *db, const char *vtype, const expected_int_distance_case *tc) {
    char tbl[64];
    char sql[1024];
    char msg[256];
    double eps = eps_for_int_type(tc, vtype);

    snprintf(tbl, sizeof(tbl), "tdist_%s_%s", tc->distance_name, vtype);
    for (char *p = tbl; *p; p++) if (*p >= 'A' && *p <= 'Z') *p += 32;

    if (setup_table(db, tbl, vtype, tc->distance_name, 4, distance_int_vecs, distance_int_nvecs) != 0) {
        snprintf(msg, sizeof(msg), "%s/%s int distance setup", vtype, tc->distance_name);
        ASSERT(0, msg);
        return;
    }

    scan_result r = {0};
    snprintf(sql, sizeof(sql),
             "SELECT id, distance FROM vector_full_scan('%s', 'v', vector_as_%s('%s')) ORDER BY id;",
             tbl, vtype, distance_int_query);
    char *err = NULL;
    int rc = sqlite3_exec(db, sql, scan_cb, &r, &err);
    snprintf(msg, sizeof(msg), "%s/%s int distance query executes", vtype, tc->distance_name);
    ASSERT(rc == SQLITE_OK, msg);
    if (err) { printf("  err: %s\n", err); sqlite3_free(err); }
    if (rc != SQLITE_OK) return;

    snprintf(msg, sizeof(msg), "%s/%s int distance query returns all rows", vtype, tc->distance_name);
    ASSERT(r.count == distance_int_nvecs, msg);
    if (r.count != distance_int_nvecs) return;

    for (int i = 0; i < distance_int_nvecs; i++) {
        int id_ok = (r.ids[i] == (i + 1));
        snprintf(msg, sizeof(msg), "%s/%s int row id matches expected (row %d)",
                 vtype, tc->distance_name, i + 1);
        ASSERT(id_ok, msg);

        double diff = fabs(r.distances[i] - tc->expected[i]);
        int within_eps = diff <= eps;
        snprintf(msg, sizeof(msg), "%s/%s int distance within epsilon (id=%d, diff=%.8g, eps=%.3g)",
                 vtype, tc->distance_name, i + 1, diff, eps);
        ASSERT(within_eps, msg);
    }
}

static void test_distance_functions_int(sqlite3 *db) {
    const expected_int_distance_case cases[] = {
        {
            .distance_name = "L2",
            .eps_i8 = 1e-6,
            .eps_u8 = 1e-6,
            .expected = {
                9.949874371066199,
                12.529964086141668,
                13.674794331177344,
                4.472135954999580,
                15.556349186104045,
                12.806248474865697,
                11.704699910719626,
                13.601470508735444,
                12.124355652982141,
                4.242640687119285
            }
        },
        {
            .distance_name = "SQUARED_L2",
            .eps_i8 = 1e-6,
            .eps_u8 = 1e-6,
            .expected = {99.0, 157.0, 187.0, 20.0, 242.0, 164.0, 137.0, 185.0, 147.0, 18.0}
        },
        {
            .distance_name = "COSINE",
            .eps_i8 = 1e-6,
            .eps_u8 = 1e-6,
            .expected = {
                0.197058901598547,
                0.278725549597720,
                0.161317797973194,
                0.036913175313846,
                0.449627749704491,
                0.182558273343614,
                0.126858993881120,
                0.205091387999948,
                0.144927951966812,
                0.000283884548207
            }
        },
        {
            .distance_name = "DOT",
            .eps_i8 = 1e-6,
            .eps_u8 = 1e-6,
            .expected = {-165.0, -203.0, -337.0, -256.0, -148.0, -300.0, -333.0, -295.0, -323.0, -346.0}
        },
        {
            .distance_name = "L1",
            .eps_i8 = 1e-6,
            .eps_u8 = 1e-6,
            .expected = {19.0, 23.0, 19.0, 8.0, 30.0, 24.0, 21.0, 25.0, 19.0, 8.0}
        }
    };
    const int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
    const char *types[] = {"i8", "u8"};

    for (int t = 0; t < 2; t++) {
        for (int i = 0; i < ncases; i++) {
            test_one_int_distance_case(db, types[t], &cases[i]);
        }
    }
}

static void test_distance_functions_hamming(sqlite3 *db) {
    const char *tbl = "tdist_hamming_bit";
    const double expected[] = {3.0, 5.0, 3.0, 5.0, 4.0, 4.0, 4.0, 3.0, 5.0, 4.0};
    char sql[1024];
    char msg[256];

    if (setup_table(db, tbl, "bit", "HAMMING", 8, bit_vecs, bit_nvecs) != 0) {
        ASSERT(0, "bit/HAMMING distance setup");
        return;
    }

    scan_result r = {0};
    snprintf(sql, sizeof(sql),
             "SELECT id, distance FROM vector_full_scan('%s', 'v', vector_as_bit('%s')) ORDER BY id;",
             tbl, bit_query);
    char *err = NULL;
    int rc = sqlite3_exec(db, sql, scan_cb, &r, &err);
    ASSERT(rc == SQLITE_OK, "bit/HAMMING distance query executes");
    if (err) { printf("  err: %s\n", err); sqlite3_free(err); }
    if (rc != SQLITE_OK) return;

    ASSERT(r.count == bit_nvecs, "bit/HAMMING distance query returns all rows");
    if (r.count != bit_nvecs) return;

    for (int i = 0; i < bit_nvecs; i++) {
        int id_ok = (r.ids[i] == (i + 1));
        snprintf(msg, sizeof(msg), "bit/HAMMING row id matches expected (row %d)", i + 1);
        ASSERT(id_ok, msg);

        int exact_match = (r.distances[i] == expected[i]);
        snprintf(msg, sizeof(msg), "bit/HAMMING distance matches exactly (id=%d)", i + 1);
        ASSERT(exact_match, msg);
    }
}

/* ---------- Test: malformed input and failure paths ---------- */

/* Like exec_scan_sql but keeps the step() return code, which the tests below need in
   order to tell "rejected cleanly" from "produced a row it should not have". */
static int run_scan(sqlite3 *db, const char *sql, scan_result *r) {
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) return rc;

    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        if (r->count < 64) {
            r->ids[r->count] = sqlite3_column_int(stmt, 0);
            r->distances[r->count] = sqlite3_column_double(stmt, 1);
        }
        r->count++;
    }

    sqlite3_finalize(stmt);
    return (rc == SQLITE_DONE) ? SQLITE_OK : rc;
}

static void test_malformed_input(sqlite3 *db) {
    printf("\n=== Malformed input and failure paths ===\n");
    char sql[1024];

    /*
     * A k whose byte count overflows an int. sqlite3_malloc() takes an int, so
     * k=536870913 asked for 0x100000008 bytes, got 8, and the memset that follows
     * overran the top-k arrays. It has to fail cleanly, and leave a usable cursor.
     */
    {
        const char *tbl = "tbad_bigk";
        if (setup_table(db, tbl, "f32", "L2", 4, float_vecs, float_nvecs) != 0) {
            ASSERT(0, "huge k setup");
        } else {
            scan_result r = {0};
            snprintf(sql, sizeof(sql),
                     "SELECT id, distance FROM vector_full_scan('%s','v',vector_as_f32('%s'),536870913);",
                     tbl, float_query);
            int rc = run_scan(db, sql, &r);
            ASSERT(rc != SQLITE_OK, "huge k is rejected instead of overflowing the top-k arrays");

            scan_result r2 = {0};
            snprintf(sql, sizeof(sql),
                     "SELECT id, distance FROM vector_full_scan('%s','v',vector_as_f32('%s'),3);",
                     tbl, float_query);
            rc = run_scan(db, sql, &r2);
            ASSERT(rc == SQLITE_OK && r2.count == 3, "a sane k still works after a huge one");
        }
    }

    /*
     * _sqliteai_vector is an ordinary writable table and PRIMARY KEY on a rowid table
     * does not imply NOT NULL, so a row with a NULL key used to reach strcmp(NULL).
     */
    {
        const char *tbl = "tbad_nullkey";
        snprintf(sql, sizeof(sql), "CREATE TABLE \"%s\" (id INTEGER PRIMARY KEY, v BLOB);", tbl);
        exec_sql(db, sql);
        snprintf(sql, sizeof(sql),
                 "INSERT INTO _sqliteai_vector (tblname,colname,key,value) VALUES ('%s','v',NULL,1);", tbl);
        int rc = exec_sql(db, sql);
        ASSERT(rc == SQLITE_OK, "a NULL metadata key can be stored");

        snprintf(sql, sizeof(sql),
                 "SELECT vector_init('%s','v','type=f32,dimension=4,distance=L2');", tbl);
        rc = exec_sql(db, sql);
        ASSERT(rc == SQLITE_OK, "vector_init skips a NULL metadata key instead of crashing");
    }

    /*
     * A quant chunk that claims zero vectors. Zero is the streaming scans' "load the
     * next chunk" sentinel, so such a chunk slipped past the length check and one row
     * was read from past the end of its blob.
     */
    {
        const char *tbl = "tbad_zerocount";
        if (setup_table(db, tbl, "f32", "L2", 4, float_vecs, float_nvecs) != 0) {
            ASSERT(0, "zero-count chunk setup");
        } else {
            snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s','v','qtype=UINT8');", tbl);
            ASSERT(exec_sql(db, sql) == SQLITE_OK, "zero-count chunk: quantize succeeds");

            scan_result before = {0};
            snprintf(sql, sizeof(sql),
                     "SELECT id, distance FROM vector_quantize_scan('%s','v',vector_as_f32('%s'));",
                     tbl, float_query);
            ASSERT(run_scan(db, sql, &before) == SQLITE_OK, "zero-count chunk: scan works before tampering");

            snprintf(sql, sizeof(sql),
                     "INSERT INTO \"vector0_%s_v\" (rowid1,rowid2,counter,data) VALUES (0,0,0,x'00');", tbl);
            ASSERT(exec_sql(db, sql) == SQLITE_OK, "zero-count chunk can be stored");

            scan_result streaming = {0};
            snprintf(sql, sizeof(sql),
                     "SELECT id, distance FROM vector_quantize_scan('%s','v',vector_as_f32('%s'));",
                     tbl, float_query);
            int rc = run_scan(db, sql, &streaming);
            ASSERT(rc != SQLITE_OK, "streaming scan rejects a chunk claiming zero vectors");
            ASSERT(streaming.count <= before.count, "streaming scan invents no extra row");

            scan_result topk = {0};
            snprintf(sql, sizeof(sql),
                     "SELECT id, distance FROM vector_quantize_scan('%s','v',vector_as_f32('%s'),5);",
                     tbl, float_query);
            rc = run_scan(db, sql, &topk);
            ASSERT(rc != SQLITE_OK, "top-k scan rejects a chunk claiming zero vectors");
        }
    }

    /*
     * A vector_quantize that fails part way through. The savepoint rolls the shadow
     * table back, so the in-memory q_type/scale/offset have to go back too: otherwise
     * the next scan reads the chunks at the wrong stride and reports made-up rowids.
     * 1BIT skips the min/max pass, so the undersized blob is caught in the later one.
     */
    {
        const char *tbl = "tbad_rollback";
        if (setup_table(db, tbl, "f32", "L2", 4, float_vecs, float_nvecs) != 0) {
            ASSERT(0, "quantize rollback setup");
        } else {
            snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s','v','qtype=UINT8');", tbl);
            ASSERT(exec_sql(db, sql) == SQLITE_OK, "quantize rollback: UINT8 quantize succeeds");

            scan_result before = {0};
            snprintf(sql, sizeof(sql),
                     "SELECT id, distance FROM vector_quantize_scan('%s','v',vector_as_f32('%s'),5) ORDER BY distance;",
                     tbl, float_query);
            ASSERT(run_scan(db, sql, &before) == SQLITE_OK, "quantize rollback: scan works before");

            snprintf(sql, sizeof(sql), "INSERT INTO \"%s\" (id, v) VALUES (9999, x'0001');", tbl);
            ASSERT(exec_sql(db, sql) == SQLITE_OK, "quantize rollback: undersized blob stored");

            snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s','v','qtype=1BIT');", tbl);
            ASSERT(exec_sql(db, sql) != SQLITE_OK, "quantize rollback: 1BIT quantize fails on the bad blob");

            snprintf(sql, sizeof(sql), "DELETE FROM \"%s\" WHERE id = 9999;", tbl);
            exec_sql(db, sql);

            scan_result after = {0};
            snprintf(sql, sizeof(sql),
                     "SELECT id, distance FROM vector_quantize_scan('%s','v',vector_as_f32('%s'),5) ORDER BY distance;",
                     tbl, float_query);
            ASSERT(run_scan(db, sql, &after) == SQLITE_OK, "quantize rollback: scan still works after the failure");
            ASSERT(after.count == before.count, "quantize rollback: same number of rows as before");

            int same = (after.count == before.count);
            for (int i = 0; same && i < after.count; i++) {
                if (after.ids[i] != before.ids[i]) same = 0;
                if (after.distances[i] != before.distances[i]) same = 0;
            }
            ASSERT(same, "quantize rollback: same rowids and distances as before the failed call");
        }
    }

    /*
     * The optional dimension argument has to hold a BLOB to the size it names, as it
     * already did for TEXT and for BIT: a wrong-sized vector is otherwise stored and
     * then skipped in silence by every scan.
     */
    {
        sqlite3_stmt *stmt = NULL;
        int rc = sqlite3_prepare_v2(db, "SELECT length(vector_as_f32(x'0000000000000000', 4));", -1, &stmt, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_step(stmt);
        ASSERT(rc != SQLITE_ROW, "vector_as_f32 rejects a BLOB that does not match the given dimension");
        sqlite3_finalize(stmt);

        stmt = NULL;
        rc = sqlite3_prepare_v2(db, "SELECT length(vector_as_f32(x'0000000000000000', 2));", -1, &stmt, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_step(stmt);
        ASSERT(rc == SQLITE_ROW && sqlite3_column_int(stmt, 0) == 8, "vector_as_f32 accepts a BLOB of the right dimension");
        sqlite3_finalize(stmt);

        /*
         * The size in the rejection message is a size_t behind a %lld, so it has to be
         * reported whole. context_result_error() carries no printf format attribute, so
         * nothing but a runtime check covers the conversion.
         */
        stmt = NULL;
        rc = sqlite3_prepare_v2(db, "SELECT vector_as_f32(x'00000000', 16777216);", -1, &stmt, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_step(stmt);
        ASSERT(rc != SQLITE_ROW, "vector_as_f32 rejects a 4-byte BLOB offered as 16777216 dimensions");
        {
            const char *msg = sqlite3_errmsg(db);
            ASSERT(msg && strstr(msg, "67108864") != NULL, "the rejection reports the expected size");
            if (!msg || !strstr(msg, "67108864")) printf("  msg: %s\n", msg ? msg : "(none)");
        }
        sqlite3_finalize(stmt);

        /* past the dimension bound it is refused before any size is computed at all */
        stmt = NULL;
        rc = sqlite3_prepare_v2(db, "SELECT vector_as_f32(x'00000000', 1073741824);", -1, &stmt, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_step(stmt);
        ASSERT(rc != SQLITE_ROW, "vector_as_f32 rejects a dimension past the bound");
        sqlite3_finalize(stmt);

        stmt = NULL;
        rc = sqlite3_prepare_v2(db, "SELECT length(vector_as_f32(x'0000000000000000'));", -1, &stmt, NULL);
        if (rc == SQLITE_OK) rc = sqlite3_step(stmt);
        ASSERT(rc == SQLITE_ROW && sqlite3_column_int(stmt, 0) == 8, "vector_as_f32 still accepts a BLOB with no dimension given");
        sqlite3_finalize(stmt);
    }

    /*
     * An unbounded dimension overflowed the size arithmetic downstream. The one that
     * crashed outright: (dim/2)*12 in turbo_rotation_plan_init() wraps negative past
     * 357913941, which skipped the allocation of the coordinate arrays and still
     * reported the plan as valid, so building a TurboQuant index on an EMPTY table
     * wrote through a NULL pointer. The dimension is now range-checked where it is
     * parsed, which is upstream of every one of those computations.
     */
    {
        const char *tbl = "tbad_dim";
        snprintf(sql, sizeof(sql), "CREATE TABLE \"%s\" (id INTEGER PRIMARY KEY, v BLOB);", tbl);
        exec_sql(db, sql);

        struct { const char *dim; int ok; const char *what; } cases[] = {
            {"4",          1, "a small dimension is accepted"},
            {"16777216",   1, "the largest allowed dimension is accepted"},
            {"16777217",   0, "one past the bound is rejected"},
            {"400000000",  0, "the dimension that overflowed the TurboQuant plan is rejected"},
            {"2147483647", 0, "INT_MAX is rejected"},
            /* (int)strtol() used to wrap this to 4 and accept it as a valid dimension */
            {"4294967300", 0, "a value above INT_MAX is rejected, not wrapped"},
        };

        for (unsigned i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
            char msg[160];
            /* a fresh column name each time: vector_init keeps the first dimension it
               is given for a table/column pair and rejects later disagreements */
            snprintf(sql, sizeof(sql), "ALTER TABLE \"%s\" ADD COLUMN c%u BLOB;", tbl, i);
            exec_sql(db, sql);
            snprintf(sql, sizeof(sql), "SELECT vector_init('%s','c%u','type=f32,dimension=%s');", tbl, i, cases[i].dim);
            int rc = exec_sql(db, sql);
            snprintf(msg, sizeof(msg), "dimension=%s: %s", cases[i].dim, cases[i].what);
            ASSERT(cases[i].ok ? (rc == SQLITE_OK) : (rc != SQLITE_OK), msg);
        }

        /* and the quantize that used to crash is now unreachable: init refuses first */
        snprintf(sql, sizeof(sql), "ALTER TABLE \"%s\" ADD COLUMN turbo BLOB;", tbl);
        exec_sql(db, sql);
        snprintf(sql, sizeof(sql), "SELECT vector_init('%s','turbo','type=f32,dimension=400000000,distance=COSINE');", tbl);
        ASSERT(exec_sql(db, sql) != SQLITE_OK, "the TurboQuant crash case is refused at vector_init");
        snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s','turbo','qtype=TURBO');", tbl);
        ASSERT(exec_sql(db, sql) != SQLITE_OK, "and vector_quantize on it reports no context instead of crashing");
    }

    /*
     * max_memory: 0 is a real setting ("use whatever the index needs") and used to be
     * indistinguishable from a parse failure, which was itself silently ignored.
     */
    {
        const char *tbl = "tbad_maxmemory";
        if (setup_table(db, tbl, "f32", "L2", 4, float_vecs, float_nvecs) != 0) {
            ASSERT(0, "max_memory setup");
        } else {
            snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s','v','qtype=UINT8,max_memory=0');", tbl);
            ASSERT(exec_sql(db, sql) == SQLITE_OK, "max_memory=0 is accepted");

            scan_result r = {0};
            snprintf(sql, sizeof(sql),
                     "SELECT id, distance FROM vector_quantize_scan('%s','v',vector_as_f32('%s'),5);",
                     tbl, float_query);
            ASSERT(run_scan(db, sql, &r) == SQLITE_OK && r.count == 5, "max_memory=0 quantizes a usable index");

            snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s','v','qtype=UINT8,max_memory=banana');", tbl);
            ASSERT(exec_sql(db, sql) != SQLITE_OK, "an unparseable max_memory is reported, not ignored");

            snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s','v','qtype=UINT8,max_memory=1MB');", tbl);
            ASSERT(exec_sql(db, sql) == SQLITE_OK, "max_memory with a unit suffix is accepted");
        }
    }
}

/* ---------- Test: a table in an attached database (sourcedb) ---------- */

/*
 * A program that keeps one connection and attaches one database after another under
 * the same name runs vector_init() with sourcedb=<name> after each ATTACH. Every
 * statement for that table then names the database, and each vector_init() reads the
 * table and its quantization metadata again, since the name now points at another file.
 */

#define SOURCEDB_OPTS "type=f32,dimension=4,distance=L2"

static void sourcedb_vector(int i, float mul, float out[4]) {
    for (int j = 0; j < 4; ++j) out[j] = mul * (float)sin(0.7 * i + 1.3 * j + 0.5);
}

/* Writes table docs(id, v) with n vectors scaled by mul into its own file, on a
   connection where that file is main. With quantize_opts the extension is loaded and
   the column quantized; without it the file never sees the extension. */
static int sourcedb_make(const char *path, const char *create, float mul, int n, const char *quantize_opts) {
    sqlite3 *db = NULL;
    sqlite3_stmt *stmt = NULL;
    char sql[512];
    int ok = 0;

    unlink(path);
    if (sqlite3_open(path, &db) != SQLITE_OK) goto done;
    if (quantize_opts && sqlite3_vector_init(db, NULL, NULL) != SQLITE_OK) goto done;
    if (exec_sql(db, create) != SQLITE_OK) goto done;
    if (sqlite3_prepare_v2(db, "INSERT INTO docs (id, v) VALUES (?1, ?2);", -1, &stmt, NULL) != SQLITE_OK) goto done;
    for (int i = 0; i < n; ++i) {
        float v[4];
        sourcedb_vector(i, mul, v);
        sqlite3_reset(stmt);
        sqlite3_bind_int(stmt, 1, i + 1);
        sqlite3_bind_blob(stmt, 2, v, (int)sizeof(v), SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) != SQLITE_DONE) goto done;
    }
    sqlite3_finalize(stmt);
    stmt = NULL;

    if (quantize_opts) {
        if (exec_sql(db, "SELECT vector_init('docs', 'v', '" SOURCEDB_OPTS "');") != SQLITE_OK) goto done;
        snprintf(sql, sizeof(sql), "SELECT vector_quantize('docs', 'v', '%s');", quantize_opts);
        if (exec_sql(db, sql) != SQLITE_OK) goto done;
    }
    ok = 1;

done:
    if (stmt) sqlite3_finalize(stmt);
    sqlite3_close(db);
    return ok ? 0 : -1;
}

/* The answer the file gives on a connection of its own, where docs is in main. */
static int sourcedb_reference(const char *path, const char *sql, const float *q, scan_result *r) {
    sqlite3 *db = NULL;
    memset(r, 0, sizeof(*r));
    int rc = sqlite3_open(path, &db);
    if (rc == SQLITE_OK) rc = sqlite3_vector_init(db, NULL, NULL);
    if (rc == SQLITE_OK) rc = exec_sql(db, "SELECT vector_init('docs', 'v', '" SOURCEDB_OPTS "');");
    if (rc == SQLITE_OK) rc = exec_bound_scan_sql(db, sql, q, 4, r);
    sqlite3_close(db);
    return rc;
}

static int sourcedb_same(const scan_result *a, const scan_result *b) {
    if (a->count == 0 || a->count != b->count) return 0;
    for (int i = 0; i < a->count && i < 64; ++i) {
        if (a->ids[i] != b->ids[i]) return 0;
        if (fabs(a->distances[i] - b->distances[i]) > 1e-9) return 0;
    }
    return 1;
}

static int sourcedb_attach(sqlite3 *db, const char *path, int readonly) {
    char sql[512];
    if (readonly) snprintf(sql, sizeof(sql), "ATTACH 'file:%s?mode=ro' AS extdb;", path);
    else snprintf(sql, sizeof(sql), "ATTACH '%s' AS extdb;", path);
    return exec_sql(db, sql);
}

static int sourcedb_init(sqlite3 *db) {
    return sqlite3_exec(db, "SELECT vector_init('docs', 'v', '" SOURCEDB_OPTS ",sourcedb=extdb');", NULL, NULL, NULL);
}

static int sourcedb_scan(sqlite3 *db, const char *sql, const float *q, scan_result *r) {
    memset(r, 0, sizeof(*r));
    return exec_bound_scan_sql(db, sql, q, 4, r);
}

/* Leaves a scan finished (how 0), reset after one row (1) or open after one row (2),
   then tries DETACH while the statement still exists. */
static int sourcedb_detach_after(sqlite3 *db, const char *sql, const float *q, int how, char *err, size_t errsize) {
    sqlite3_stmt *stmt = NULL;
    if (err && errsize) err[0] = 0;
    int rc = sqlite3_prepare_v2(db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) return rc;
    sqlite3_bind_blob(stmt, 1, q, 4 * (int)sizeof(float), SQLITE_STATIC);
    if (how == 0) {
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {}
    } else {
        rc = sqlite3_step(stmt);
        if (how == 1) sqlite3_reset(stmt);
    }
    if (rc != SQLITE_ROW && rc != SQLITE_DONE) {
        sqlite3_finalize(stmt);
        return rc;
    }
    char *msg = NULL;
    rc = sqlite3_exec(db, "DETACH extdb;", NULL, NULL, &msg);
    if (msg && err) snprintf(err, errsize, "%s", msg);
    sqlite3_free(msg);
    sqlite3_finalize(stmt);
    return rc;
}

static sqlite3_int64 sourcedb_count(sqlite3 *db, const char *sql) {
    sqlite3_stmt *stmt = NULL;
    sqlite3_int64 value = -1;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) == SQLITE_OK && sqlite3_step(stmt) == SQLITE_ROW) value = sqlite3_column_int64(stmt, 0);
    sqlite3_finalize(stmt);
    return value;
}

static sqlite3 *sourcedb_open(void) {
    sqlite3 *db = NULL;
    if (sqlite3_open_v2(":memory:", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_URI, NULL) != SQLITE_OK) return NULL;
    if (sqlite3_vector_init(db, NULL, NULL) != SQLITE_OK) { sqlite3_close(db); return NULL; }
    return db;
}

static void test_sourcedb(void) {
    printf("\n=== Attached database (sourcedb) ===\n");

    const char *docs = "CREATE TABLE docs (id INTEGER PRIMARY KEY, v BLOB);";
    const char *full = "SELECT id, distance FROM vector_full_scan('docs', 'v', ?1, 5);";
    const char *fstream = "SELECT id, distance FROM vector_full_scan('docs', 'v', ?1) ORDER BY distance, id LIMIT 5;";
    const char *quant = "SELECT id, distance FROM vector_quantize_scan('docs', 'v', ?1, 5);";
    const char *qstream = "SELECT id, distance FROM vector_quantize_scan('docs', 'v', ?1) ORDER BY distance, id LIMIT 5;";
    const float q[4] = {0.3f, -0.2f, 0.5f, 0.1f};

    char a[256], b[256], plain[256], wr[256], fresh[256], turbo[256], onebit[256], ca[256], cb[256];
    long pid = (long)getpid();
    snprintf(a, sizeof(a), "/tmp/sqlite_vector_sourcedb_a_%ld.db", pid);
    snprintf(b, sizeof(b), "/tmp/sqlite_vector_sourcedb_b_%ld.db", pid);
    snprintf(plain, sizeof(plain), "/tmp/sqlite_vector_sourcedb_plain_%ld.db", pid);
    snprintf(wr, sizeof(wr), "/tmp/sqlite_vector_sourcedb_wr_%ld.db", pid);
    snprintf(fresh, sizeof(fresh), "/tmp/sqlite_vector_sourcedb_fresh_%ld.db", pid);
    snprintf(turbo, sizeof(turbo), "/tmp/sqlite_vector_sourcedb_turbo_%ld.db", pid);
    snprintf(onebit, sizeof(onebit), "/tmp/sqlite_vector_sourcedb_1bit_%ld.db", pid);
    snprintf(ca, sizeof(ca), "/tmp/sqlite_vector_sourcedb_ca_%ld.db", pid);
    snprintf(cb, sizeof(cb), "/tmp/sqlite_vector_sourcedb_cb_%ld.db", pid);

    /* A and B hold the same directions, B ten times longer: INT8 gives each its own scale */
    ASSERT(sourcedb_make(a, docs, 1.0f, 40, "qtype=INT8") == 0, "sourcedb: database A made and quantized as INT8");
    ASSERT(sourcedb_make(b, docs, 10.0f, 40, "qtype=INT8") == 0, "sourcedb: database B made with ten times the range");
    ASSERT(sourcedb_make(plain, docs, 1.0f, 40, NULL) == 0, "sourcedb: database made without the extension");
    ASSERT(sourcedb_make(fresh, docs, 1.0f, 40, NULL) == 0, "sourcedb: database to quantize through the attachment");
    ASSERT(sourcedb_make(turbo, docs, 1.0f, 40, "qtype=TURBO") == 0, "sourcedb: database quantized as TURBO");
    ASSERT(sourcedb_make(onebit, docs, 1.0f, 40, "qtype=1BIT") == 0, "sourcedb: database quantized as 1BIT");
    ASSERT(sourcedb_make(ca, docs, 1.0f, 40, "qtype=INT8") == 0 && sourcedb_make(cb, docs, 10.0f, 40, "qtype=INT8") == 0,
           "sourcedb: two more quantized databases, for vector_quantize_cleanup");
    ASSERT(sourcedb_make(wr, "CREATE TABLE docs (id INTEGER PRIMARY KEY, v BLOB) WITHOUT ROWID;", 1.0f, 40, NULL) == 0,
           "sourcedb: WITHOUT ROWID database made");

    scan_result ra_full, ra_fstream, ra_quant, ra_qstream, rb_full, rb_quant, rb_qstream, rt_quant, ro_quant;
    ASSERT(sourcedb_reference(a, full, q, &ra_full) == SQLITE_OK && ra_full.count == 5, "sourcedb: A answers a full scan on its own");
    sourcedb_reference(a, fstream, q, &ra_fstream);
    sourcedb_reference(a, quant, q, &ra_quant);
    sourcedb_reference(a, qstream, q, &ra_qstream);
    sourcedb_reference(b, full, q, &rb_full);
    sourcedb_reference(b, quant, q, &rb_quant);
    sourcedb_reference(b, qstream, q, &rb_qstream);
    sourcedb_reference(turbo, quant, q, &rt_quant);
    sourcedb_reference(onebit, quant, q, &ro_quant);
    ASSERT(ra_quant.count == 5 && rb_quant.count == 5 && !sourcedb_same(&ra_quant, &rb_quant),
           "sourcedb: A and B give different INT8 answers, so a stale scale shows");

    sqlite3 *db = sourcedb_open();
    ASSERT(db != NULL, "sourcedb: connection with an in-memory main opens");
    if (!db) return;

    scan_result r;
    char err[256];

    /* the table exists only in the attached database */
    sourcedb_attach(db, a, 0);
    ASSERT(sourcedb_init(db) == SQLITE_OK, "sourcedb: vector_init finds a table that exists only in extdb");
    ASSERT(sourcedb_scan(db, full, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_full), "sourcedb: full scan top-k reads extdb");
    ASSERT(sourcedb_scan(db, fstream, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_fstream), "sourcedb: streaming full scan reads extdb");
    ASSERT(sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_quant), "sourcedb: INT8 scan uses A's own scale and offset");
    ASSERT(sourcedb_scan(db, qstream, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_qstream), "sourcedb: streaming INT8 scan reads extdb");
    ASSERT(sourcedb_count(db, "SELECT count(*) FROM main.sqlite_master WHERE name LIKE 'vector0_%';") == 0 &&
           sourcedb_count(db, "SELECT count(*) FROM main._sqliteai_vector;") == 0,
           "sourcedb: nothing is written to main");

    /* another file under the same name */
    ASSERT(exec_sql(db, "DETACH extdb;") == SQLITE_OK, "sourcedb: DETACH after finished scans");
    sourcedb_attach(db, b, 0);
    ASSERT(sourcedb_init(db) == SQLITE_OK, "sourcedb: vector_init again after attaching B");
    ASSERT(sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &rb_quant), "sourcedb: INT8 scan of B uses B's scale, not A's");
    ASSERT(sourcedb_scan(db, qstream, q, &r) == SQLITE_OK && sourcedb_same(&r, &rb_qstream), "sourcedb: streaming INT8 scan of B uses B's scale");
    ASSERT(sourcedb_scan(db, full, q, &r) == SQLITE_OK && sourcedb_same(&r, &rb_full), "sourcedb: full scan reads B");

    /* a preloaded copy belongs to the file it was read from */
    ASSERT(exec_sql(db, "SELECT vector_quantize_preload('docs', 'v');") == SQLITE_OK, "sourcedb: preload B");
    ASSERT(sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &rb_quant), "sourcedb: preloaded scan of B");
    ASSERT(sourcedb_count(db, "SELECT vector_quantize_memory('docs', 'v');") > 0, "sourcedb: vector_quantize_memory reads extdb");
    exec_sql(db, "DETACH extdb;");
    sourcedb_attach(db, a, 0);
    ASSERT(sourcedb_init(db) == SQLITE_OK, "sourcedb: vector_init after attaching A again");
    ASSERT(sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_quant), "sourcedb: B's preloaded copy is dropped");
    ASSERT(sourcedb_scan(db, qstream, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_qstream), "sourcedb: streaming scan does not use B's copy");

    /* a scan after a new ATTACH without vector_init is refused, not answered with A's metadata */
    exec_sql(db, "DETACH extdb;");
    sourcedb_attach(db, b, 0);
    ASSERT(sourcedb_scan(db, quant, q, &r) != SQLITE_OK, "sourcedb: scan of a new file before vector_init is refused");
    ASSERT(sourcedb_scan(db, full, q, &r) != SQLITE_OK, "sourcedb: full scan of a new file before vector_init is refused");
    ASSERT(sourcedb_init(db) == SQLITE_OK && sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &rb_quant),
           "sourcedb: vector_init makes the new file usable");
    exec_sql(db, "DETACH extdb;");
    ASSERT(sourcedb_scan(db, quant, q, &r) != SQLITE_OK, "sourcedb: scan after DETACH is refused");

    /* scans let go of the attached database */
    {
        const char *stream_sqls[] = {
            "SELECT id, distance FROM vector_full_scan('docs', 'v', ?1);",
            "SELECT id, distance FROM vector_full_scan('docs', 'v', ?1) LIMIT 2;",
            "SELECT id, distance FROM vector_quantize_scan('docs', 'v', ?1);",
            "SELECT id, distance FROM vector_quantize_scan('docs', 'v', ?1) LIMIT 2;",
            "SELECT id, distance FROM vector_quantize_scan('docs', 'v', ?1, 3);",
        };
        const char *names[] = {"full scan", "full scan with LIMIT", "INT8 scan", "INT8 scan with LIMIT", "INT8 top-k scan"};
        char msg[256];
        for (int i = 0; i < 5; ++i) {
            sourcedb_attach(db, a, 0);
            sourcedb_init(db);
            snprintf(msg, sizeof(msg), "sourcedb: DETACH after a finished %s", names[i]);
            ASSERT(sourcedb_detach_after(db, stream_sqls[i], q, 0, err, sizeof(err)) == SQLITE_OK, msg);

            sourcedb_attach(db, a, 0);
            sourcedb_init(db);
            snprintf(msg, sizeof(msg), "sourcedb: DETACH after a %s reset part way", names[i]);
            ASSERT(sourcedb_detach_after(db, stream_sqls[i], q, 1, err, sizeof(err)) == SQLITE_OK, msg);
        }
        /* a statement still part way through holds the database, as with any table */
        sourcedb_attach(db, a, 0);
        sourcedb_init(db);
        int rc = sourcedb_detach_after(db, stream_sqls[0], q, 2, err, sizeof(err));
        ASSERT(rc != SQLITE_OK && strstr(err, "locked") != NULL, "sourcedb: DETACH is refused while a streaming scan is part way");
        exec_sql(db, "DETACH extdb;");
    }

    /* read-only */
    ASSERT(sourcedb_attach(db, a, 1) == SQLITE_OK, "sourcedb: A attached read-only");
    ASSERT(sourcedb_init(db) == SQLITE_OK, "sourcedb: vector_init on a read-only attachment");
    ASSERT(sourcedb_scan(db, full, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_full), "sourcedb: read-only full scan");
    ASSERT(sourcedb_scan(db, fstream, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_fstream), "sourcedb: read-only streaming full scan");
    ASSERT(sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_quant), "sourcedb: read-only INT8 scan");
    ASSERT(sourcedb_scan(db, qstream, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_qstream), "sourcedb: read-only streaming INT8 scan");
    ASSERT(exec_sql(db, "SELECT vector_quantize_preload('docs', 'v');") == SQLITE_OK, "sourcedb: read-only preload");
    ASSERT(sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_quant), "sourcedb: read-only preloaded scan");
    ASSERT(sqlite3_exec(db, "SELECT vector_quantize('docs', 'v');", NULL, NULL, NULL) != SQLITE_OK, "sourcedb: vector_quantize on a read-only attachment fails");
    ASSERT(sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_quant), "sourcedb: the index is intact after the failed vector_quantize");
    exec_sql(db, "DETACH extdb;");

    /* a database the extension never touched: no _sqliteai_vector in it */
    ASSERT(sourcedb_attach(db, plain, 1) == SQLITE_OK, "sourcedb: database without metadata attached read-only");
    ASSERT(sourcedb_init(db) == SQLITE_OK, "sourcedb: vector_init without a metadata table");
    ASSERT(sourcedb_scan(db, full, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_full), "sourcedb: full scan without a metadata table");
    exec_sql(db, "DETACH extdb;");

    /* WITHOUT ROWID: the primary key is read from extdb's schema */
    sourcedb_attach(db, wr, 1);
    ASSERT(sourcedb_init(db) == SQLITE_OK, "sourcedb: vector_init on a WITHOUT ROWID table in extdb");
    ASSERT(sourcedb_scan(db, full, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_full), "sourcedb: WITHOUT ROWID full scan");
    exec_sql(db, "DETACH extdb;");

    /* TURBO and 1BIT */
    sourcedb_attach(db, turbo, 0);
    ASSERT(sourcedb_init(db) == SQLITE_OK && sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &rt_quant),
           "sourcedb: TURBO scan reads extdb");
    exec_sql(db, "DETACH extdb;");
    sourcedb_attach(db, onebit, 0);
    ASSERT(sourcedb_init(db) == SQLITE_OK && sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &ro_quant),
           "sourcedb: 1BIT scan after a TURBO one uses 1BIT");
    exec_sql(db, "DETACH extdb;");

    /* quantizing through the attachment writes into it */
    sourcedb_attach(db, fresh, 0);
    sourcedb_init(db);
    ASSERT(exec_sql(db, "SELECT vector_quantize('docs', 'v', 'qtype=INT8');") == SQLITE_OK, "sourcedb: vector_quantize through the attachment");
    ASSERT(sourcedb_count(db, "SELECT count(*) FROM extdb.sqlite_master WHERE name = 'vector0_docs_v';") == 1 &&
           sourcedb_count(db, "SELECT count(*) FROM extdb._sqliteai_vector WHERE tblname = 'docs';") > 0,
           "sourcedb: the index and its metadata are in extdb");
    ASSERT(sourcedb_count(db, "SELECT count(*) FROM main.sqlite_master WHERE name LIKE 'vector0_%';") == 0 &&
           sourcedb_count(db, "SELECT count(*) FROM main._sqliteai_vector;") == 0,
           "sourcedb: and not in main");
    ASSERT(sourcedb_scan(db, quant, q, &r) == SQLITE_OK && sourcedb_same(&r, &ra_quant), "sourcedb: scan of the new index matches A");
    exec_sql(db, "SELECT vector_quantize_cleanup('docs', 'v');");
    ASSERT(sourcedb_count(db, "SELECT count(*) FROM extdb.sqlite_master WHERE name = 'vector0_docs_v';") == 0,
           "sourcedb: vector_quantize_cleanup drops the index in extdb");
    exec_sql(db, "DETACH extdb;");

    /* vector_quantize_cleanup and vector_quantize_memory refuse a file vector_init did not
       read, as the scans do: cleanup must not drop the index of the file attached since */
    {
        const char *cleanup = "SELECT vector_quantize_cleanup('docs', 'v');";
        const char *memory = "SELECT vector_quantize_memory('docs', 'v');";
        const char *has_index = "SELECT count(*) FROM extdb.sqlite_master WHERE name = 'vector0_docs_v';";
        sourcedb_attach(db, ca, 0);
        sourcedb_init(db);
        exec_sql(db, "DETACH extdb;");
        sourcedb_attach(db, cb, 0);
        ASSERT(sqlite3_exec(db, cleanup, NULL, NULL, NULL) != SQLITE_OK, "sourcedb: vector_quantize_cleanup of a new file before vector_init is refused");
        ASSERT(sourcedb_count(db, has_index) == 1, "sourcedb: the new file's index is still there");
        ASSERT(sqlite3_exec(db, memory, NULL, NULL, NULL) != SQLITE_OK, "sourcedb: vector_quantize_memory of a new file before vector_init is refused");
        exec_sql(db, "DETACH extdb;");
        ASSERT(sqlite3_exec(db, cleanup, NULL, NULL, NULL) != SQLITE_OK, "sourcedb: vector_quantize_cleanup after DETACH is refused");
        ASSERT(sqlite3_exec(db, memory, NULL, NULL, NULL) != SQLITE_OK, "sourcedb: vector_quantize_memory after DETACH is refused");
        sourcedb_attach(db, ca, 0);
        ASSERT(sourcedb_count(db, has_index) == 1, "sourcedb: the first file's index is still there");
        exec_sql(db, "DETACH extdb;");

        /* after vector_init the cleanup drops the index of that file and of no other */
        sourcedb_attach(db, cb, 0);
        sourcedb_init(db);
        ASSERT(sourcedb_count(db, memory) > 0, "sourcedb: vector_quantize_memory after vector_init");
        ASSERT(exec_sql(db, cleanup) == SQLITE_OK && sourcedb_count(db, has_index) == 0,
               "sourcedb: vector_quantize_cleanup after vector_init drops the new file's index");
        exec_sql(db, "DETACH extdb;");
        sourcedb_attach(db, ca, 0);
        ASSERT(sourcedb_count(db, has_index) == 1, "sourcedb: and leaves the first file's index");
        exec_sql(db, "DETACH extdb;");
    }

    /* a name that is not attached */
    ASSERT(sqlite3_exec(db, "SELECT vector_init('docs', 'v', '" SOURCEDB_OPTS ",sourcedb=nosuch');", NULL, NULL, NULL) != SQLITE_OK,
           "sourcedb: a database that is not attached is refused");
    sqlite3_close(db);

    /* the same table name in main and in extdb is one entry, bound to one database */
    {
        const char *exact = "INSERT INTO docs (id, v) VALUES (999, ?1);";
        for (int order = 0; order < 2; ++order) {
            sqlite3 *db2 = sourcedb_open();
            sqlite3_stmt *stmt = NULL;
            exec_sql(db2, docs);
            sqlite3_prepare_v2(db2, exact, -1, &stmt, NULL);
            sqlite3_bind_blob(stmt, 1, q, (int)sizeof(q), SQLITE_STATIC);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
            sourcedb_attach(db2, a, 1);

            const char *main_init = "SELECT vector_init('docs', 'v', '" SOURCEDB_OPTS "');";
            int first = (order == 0) ? sqlite3_exec(db2, main_init, NULL, NULL, NULL) : sourcedb_init(db2);
            int second = (order == 0) ? sourcedb_init(db2) : sqlite3_exec(db2, main_init, NULL, NULL, NULL);
            ASSERT(first == SQLITE_OK && second != SQLITE_OK,
                   order == 0 ? "sourcedb: main's docs initialized, extdb's docs refused" : "sourcedb: extdb's docs initialized, main's docs refused");

            sourcedb_scan(db2, full, q, &r);
            if (order == 0) ASSERT(r.count == 1 && r.ids[0] == 999, "sourcedb: the scan reads main, where the entry is bound");
            else ASSERT(sourcedb_same(&r, &ra_full), "sourcedb: the scan reads extdb, where the entry is bound");
            sqlite3_close(db2);
        }
    }

    unlink(a); unlink(b); unlink(plain); unlink(wr); unlink(fresh); unlink(turbo); unlink(onebit); unlink(ca); unlink(cb);
}

/* ---------- Test: a candidate list scored before the top k ---------- */

/*
 * "candidate IN (...)" on either scan scores only the listed rowids, so k counts among
 * them. Each answer is checked against the same scan in streaming mode with the list
 * applied by SQLite (CAST(rowid AS INTEGER) IN compares as candidate does, and keeps the
 * planner from handing the list to the scan), which gives the distance of every listed
 * row in the same arithmetic.
 */

#define CF_DIM 4
#define CF_ROWS 200          /* rows 1..200 have a vector, 201..210 have NULL */

typedef struct {
    int    count;
    int    ids[256];
    double distances[256];
} cf_result;

static void cf_vector(int i, float out[CF_DIM]) {
    for (int j = 0; j < CF_DIM; ++j) out[j] = (float)sin(0.37 * i + 1.1 * j) * (1.0f + 0.01f * (float)(i % 13));
}

static int cf_setup(sqlite3 *db, const char *tbl) {
    char sql[256];
    sqlite3_stmt *stmt = NULL;
    snprintf(sql, sizeof(sql), "CREATE TABLE \"%s\" (id INTEGER PRIMARY KEY, v BLOB);", tbl);
    if (exec_sql(db, sql) != SQLITE_OK) return -1;
    snprintf(sql, sizeof(sql), "INSERT INTO \"%s\" (id, v) VALUES (?1, ?2);", tbl);
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) != SQLITE_OK) return -1;
    for (int i = 1; i <= CF_ROWS + 10; ++i) {
        float v[CF_DIM];
        cf_vector(i, v);
        sqlite3_reset(stmt);
        sqlite3_bind_int(stmt, 1, i);
        if (i <= CF_ROWS) sqlite3_bind_blob(stmt, 2, v, (int)sizeof(v), SQLITE_TRANSIENT);
        else sqlite3_bind_null(stmt, 2);
        if (sqlite3_step(stmt) != SQLITE_DONE) { sqlite3_finalize(stmt); return -1; }
    }
    sqlite3_finalize(stmt);
    snprintf(sql, sizeof(sql), "SELECT vector_init('%s', 'v', 'type=f32,dimension=%d,distance=L2');", tbl, CF_DIM);
    return exec_sql(db, sql) == SQLITE_OK ? 0 : -1;
}

static int cf_run(sqlite3 *db, const char *sql, const float *q, cf_result *r) {
    sqlite3_stmt *stmt = NULL;
    memset(r, 0, sizeof(*r));
    int rc = sqlite3_prepare_v2(db, sql, -1, &stmt, NULL);
    if (rc != SQLITE_OK) return rc;
    sqlite3_bind_blob(stmt, 1, q, CF_DIM * (int)sizeof(float), SQLITE_STATIC);
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        if (r->count < 256) {
            r->ids[r->count] = sqlite3_column_int(stmt, 0);
            r->distances[r->count] = sqlite3_column_double(stmt, 1);
        }
        r->count++;
    }
    sqlite3_finalize(stmt);
    return (rc == SQLITE_DONE) ? SQLITE_OK : rc;
}

/* got is the top k of all (every listed row with its distance, nearest first): the same
   distances in the same order, each row's distance its own. Ties may pick either row. */
static int cf_is_topk(const cf_result *got, const cf_result *all, int k) {
    int want = all->count < k ? all->count : k;
    if (got->count != want) return 0;
    for (int i = 0; i < got->count; ++i) {
        if (fabs(got->distances[i] - all->distances[i]) > 1e-6) return 0;
        int found = 0;
        for (int j = 0; j < all->count; ++j) {
            if (all->ids[j] == got->ids[i]) { found = fabs(all->distances[j] - got->distances[i]) <= 1e-6; break; }
        }
        if (!found) return 0;
    }
    return 1;
}

/* the same rows, in any order */
static int cf_same_rows(const cf_result *a, const cf_result *b) {
    if (a->count != b->count) return 0;
    for (int i = 0; i < a->count; ++i) {
        int found = 0;
        for (int j = 0; j < b->count; ++j) {
            if (a->ids[i] == b->ids[j]) { found = fabs(a->distances[i] - b->distances[j]) <= 1e-6; break; }
        }
        if (!found) return 0;
    }
    return 1;
}

static const char *cf_lists[] = {
    "(SELECT id FROM cf_pick WHERE id % 7 = 3)",              /* a subquery, 1 in 7 */
    "(5, 17, 17, 42, NULL, 205, 999, '3', 4.0, 4.5, -1)",     /* repeats, NULL, a NULL vector, no such row, text, reals */
    "(SELECT id FROM cf_pick WHERE id <= 150)",               /* most of the table */
    "(SELECT id FROM cf_pick WHERE id > 1000)",               /* empty */
    "(201, 202, 203)",                                        /* rows with no vector only */
    "(42)",                                                   /* one constant, which SQLite turns into = 42 */
};
static const char *cf_list_names[] = {"a subquery", "repeats, NULLs and non-integers", "most of the table", "an empty list", "rows without a vector", "one value"};
#define CF_NLISTS 6

/* every list against one scan function, top-k and streaming */
static void cf_check_scan(sqlite3 *db, const char *fn, const char *tbl, const char *label, const float *q) {
    char sql[1024], msg[256];
    cf_result all, got;
    for (int l = 0; l < CF_NLISTS; ++l) {
        snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('%s', 'v', ?1) WHERE CAST(rowid AS INTEGER) IN %s ORDER BY distance, rowid;", fn, tbl, cf_lists[l]);
        int rc = cf_run(db, sql, q, &all);
        if (rc != SQLITE_OK) { snprintf(msg, sizeof(msg), "candidate %s: reference for %s runs", label, cf_list_names[l]); ASSERT(0, msg); continue; }

        for (int k = 1; k <= 64; k *= 8) {
            snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('%s', 'v', ?1, %d) WHERE candidate IN %s;", fn, tbl, k, cf_lists[l]);
            rc = cf_run(db, sql, q, &got);
            snprintf(msg, sizeof(msg), "candidate %s: top-%d among %s", label, k, cf_list_names[l]);
            ASSERT(rc == SQLITE_OK && cf_is_topk(&got, &all, k), msg);
        }

        snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('%s', 'v', ?1) WHERE candidate IN %s ORDER BY distance, rowid;", fn, tbl, cf_lists[l]);
        rc = cf_run(db, sql, q, &got);
        snprintf(msg, sizeof(msg), "candidate %s: streaming over %s", label, cf_list_names[l]);
        ASSERT(rc == SQLITE_OK && cf_same_rows(&got, &all), msg);

        snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('%s', 'v', ?1) WHERE candidate IN %s ORDER BY distance, rowid LIMIT 3;", fn, tbl, cf_lists[l]);
        rc = cf_run(db, sql, q, &got);
        snprintf(msg, sizeof(msg), "candidate %s: streaming with LIMIT over %s", label, cf_list_names[l]);
        ASSERT(rc == SQLITE_OK && cf_is_topk(&got, &all, 3), msg);
    }
}

/* steps a prepared statement once with ?1 the query and ?2 one value, then resets it */
typedef struct { int type; sqlite3_int64 i; double d; const char *t; } cf_value;
static const cf_value cf_values[] = {
    {SQLITE_INTEGER, 42, 0, NULL}, {SQLITE_INTEGER, 17, 0, NULL}, {SQLITE_NULL, 0, 0, NULL},
    {SQLITE_TEXT, 0, 0, "3"}, {SQLITE_FLOAT, 0, 4.0, NULL}, {SQLITE_FLOAT, 0, 4.5, NULL},
    {SQLITE_INTEGER, 205, 0, NULL}, {SQLITE_INTEGER, 999, 0, NULL},
};
static const int cf_value_rows[] = {1, 1, 0, 1, 1, 0, 0, 0};   /* rows each matches */
#define CF_NVALUES 8

static int cf_run_bound(sqlite3_stmt *stmt, const float *q, const cf_value *v, cf_result *r) {
    int rc;
    memset(r, 0, sizeof(*r));
    sqlite3_reset(stmt);
    sqlite3_bind_blob(stmt, 1, q, CF_DIM * (int)sizeof(float), SQLITE_STATIC);
    switch (v->type) {
        case SQLITE_INTEGER: sqlite3_bind_int64(stmt, 2, v->i); break;
        case SQLITE_FLOAT: sqlite3_bind_double(stmt, 2, v->d); break;
        case SQLITE_TEXT: sqlite3_bind_text(stmt, 2, v->t, -1, SQLITE_STATIC); break;
        default: sqlite3_bind_null(stmt, 2); break;
    }
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        if (r->count < 256) {
            r->ids[r->count] = sqlite3_column_int(stmt, 0);
            r->distances[r->count] = sqlite3_column_double(stmt, 1);
        }
        r->count++;
    }
    sqlite3_reset(stmt);
    return (rc == SQLITE_DONE) ? SQLITE_OK : rc;
}

/* "candidate = ?" and "candidate IN (?)", which SQLite turns into "= ?", have no value
   when the plan is made. Each statement is prepared once and bound again with every
   value, against SQLite's own filter on the streaming scan. A join hands the scan one
   value per row of the other table, each scored alone. */
static void cf_check_bound(sqlite3 *db, const char *fn, const char *tbl, const char *label, const float *q) {
    const char *forms[] = {
        "SELECT rowid, distance FROM %s('%s', 'v', ?1, 5) WHERE candidate = ?2;",
        "SELECT rowid, distance FROM %s('%s', 'v', ?1, 1) WHERE candidate IN (?2);",
        "SELECT rowid, distance FROM %s('%s', 'v', ?1) WHERE candidate = ?2;",
        "SELECT rowid, distance FROM %s('%s', 'v', ?1) WHERE candidate IN (?2);",
    };
    const char *names[] = {"top-5 with candidate = ?", "top-1 with candidate IN (?)", "streaming with candidate = ?", "streaming with candidate IN (?)"};
    char sql[1024], msg[256];
    sqlite3_stmt *ref = NULL;
    cf_result want[CF_NVALUES], got, all;
    int refs_ok = 1;

    snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('%s', 'v', ?1) WHERE CAST(rowid AS INTEGER) = ?2;", fn, tbl);
    if (sqlite3_prepare_v2(db, sql, -1, &ref, NULL) != SQLITE_OK) refs_ok = 0;
    for (int v = 0; refs_ok && v < CF_NVALUES; ++v) {
        if (cf_run_bound(ref, q, &cf_values[v], &want[v]) != SQLITE_OK || want[v].count != cf_value_rows[v]) refs_ok = 0;
    }
    sqlite3_finalize(ref);
    snprintf(msg, sizeof(msg), "candidate %s: reference for bound values", label);
    ASSERT(refs_ok, msg);

    for (int f = 0; f < 4; ++f) {
        sqlite3_stmt *stmt = NULL;
        int ok = refs_ok;
        snprintf(sql, sizeof(sql), forms[f], fn, tbl);
        if (sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) != SQLITE_OK) ok = 0;
        /* twice through the values, so each is bound after another */
        for (int pass = 0; ok && pass < 2; ++pass) {
            for (int v = 0; ok && v < CF_NVALUES; ++v) {
                if (cf_run_bound(stmt, q, &cf_values[v], &got) != SQLITE_OK || !cf_same_rows(&got, &want[v])) ok = 0;
            }
        }
        sqlite3_finalize(stmt);
        snprintf(msg, sizeof(msg), "candidate %s: %s, bound again with integers, NULL, text and reals", label, names[f]);
        ASSERT(ok, msg);
    }

    /* a join: every joined row with a vector, each with its own distance */
    snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('%s', 'v', ?1) WHERE CAST(rowid AS INTEGER) IN (SELECT id FROM cf_pick WHERE id %% 7 = 3) ORDER BY distance, rowid;", fn, tbl);
    int rc = cf_run(db, sql, q, &all);
    snprintf(sql, sizeof(sql), "SELECT v.rowid, v.distance FROM cf_pick t JOIN %s('%s', 'v', ?1, 5) v ON v.candidate = t.id WHERE t.id %% 7 = 3;", fn, tbl);
    snprintf(msg, sizeof(msg), "candidate %s: with k, a join scores each joined row alone and returns them all", label);
    ASSERT(rc == SQLITE_OK && all.count > 5 && cf_run(db, sql, q, &got) == SQLITE_OK && cf_same_rows(&got, &all), msg);
    snprintf(sql, sizeof(sql), "SELECT v.rowid, v.distance FROM cf_pick t JOIN %s('%s', 'v', ?1, 5) v ON v.candidate = t.id WHERE t.id %% 7 = 3 ORDER BY v.distance LIMIT 5;", fn, tbl);
    snprintf(msg, sizeof(msg), "candidate %s: a join with ORDER BY distance LIMIT 5 gives the top 5 of the joined rows", label);
    ASSERT(cf_run(db, sql, q, &got) == SQLITE_OK && cf_is_topk(&got, &all, 5), msg);
    snprintf(sql, sizeof(sql), "SELECT v.rowid, v.distance FROM cf_pick t JOIN %s('%s', 'v', ?1) v ON v.candidate = t.id WHERE t.id %% 7 = 3;", fn, tbl);
    snprintf(msg, sizeof(msg), "candidate %s: a streaming join gives the same rows", label);
    ASSERT(cf_run(db, sql, q, &got) == SQLITE_OK && cf_same_rows(&got, &all), msg);
}

/* id holds the rowid, so a condition that compares it with text gives the rows it gives on
   an INTEGER PRIMARY KEY (cf_pick.id), whether the scan takes the list or SQLite applies
   the condition, and with k large enough to return every row. */
static void cf_check_id_text(sqlite3 *db, const char *fn, const char *tbl, const char *label, const float *q) {
    const char *conds[] = {
        "id IN ('3', '4')", "id IN ('3')", "id = '3'", "id = ' 3 '", "id = '3x'", "id IN ('3', 4, '5x')",
        "id != '3'", "id NOT IN ('3', '4')", "id < '5'", "id BETWEEN '3' AND '12'",
        "id IN (SELECT CAST(id AS TEXT) FROM cf_pick WHERE id % 50 = 3)",
    };
    const int rows[] = {2, 1, 1, 1, 0, 2, CF_ROWS - 1, CF_ROWS - 2, 4, 10, 4};
    const char *names[] = {"id", "rowid"};
    char sql[1024], msg[256];
    cf_result want, got;
    for (int i = 0; i < 11; ++i) {
        snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('%s', 'v', ?1) WHERE CAST(rowid AS INTEGER) IN (SELECT id FROM cf_pick WHERE %s);", fn, tbl, conds[i]);
        int ok = cf_run(db, sql, q, &want) == SQLITE_OK && want.count == rows[i];
        for (int k = 0; k <= 250; k += 250) {
            for (int n = 0; n < 2; ++n) {
                char topk[16] = "";
                if (k) snprintf(topk, sizeof(topk), ", %d", k);
                snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('%s', 'v', ?1%s) WHERE %s%s;", fn, tbl, topk, names[n], conds[i] + 2);
                snprintf(msg, sizeof(msg), "scan %s: %s%s, %s, as on an INTEGER PRIMARY KEY", label, names[n], conds[i] + 2, k ? "with k" : "streaming");
                ASSERT(ok && cf_run(db, sql, q, &got) == SQLITE_OK && cf_same_rows(&got, &want), msg);
            }
        }
    }

    /* a text value bound when the statement runs */
    sqlite3_stmt *stmt = NULL;
    const cf_value three = {SQLITE_TEXT, 0, 0, "3"};
    const char *bound[] = {"id = ?2", "id IN (?2)"};
    for (int i = 0; i < 2; ++i) {
        snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('%s', 'v', ?1) WHERE %s;", fn, tbl, bound[i]);
        int ok = sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) == SQLITE_OK && cf_run_bound(stmt, q, &three, &got) == SQLITE_OK;
        sqlite3_finalize(stmt);
        stmt = NULL;
        snprintf(msg, sizeof(msg), "scan %s: %s bound to text", label, bound[i]);
        ASSERT(ok && got.count == 1 && got.ids[0] == 3, msg);
    }
}

static void test_candidate_filter(sqlite3 *db) {
    printf("\n=== Candidate list ===\n");

    const char *tbl = "tcf";
    float q[CF_DIM];
    cf_vector(77, q);
    q[0] += 0.05f;
    char sql[1024];
    cf_result r, ref;

    ASSERT(cf_setup(db, tbl) == 0, "candidate: table set up");
    ASSERT(exec_sql(db, "CREATE TABLE cf_pick (id INTEGER PRIMARY KEY); "
                        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 210) INSERT INTO cf_pick SELECT i FROM n;") == SQLITE_OK,
           "candidate: list table set up");

    /* full precision */
    cf_check_scan(db, "vector_full_scan", tbl, "full scan", q);
    cf_check_bound(db, "vector_full_scan", tbl, "full scan", q);

    cf_check_id_text(db, "vector_full_scan", tbl, "full scan", q);

    /* quantized: on disk in several chunks, then preloaded */
    const char *qtypes[] = {"INT8", "UINT8", "1BIT", "TURBO4", "TURBO2"};
    for (int t = 0; t < 5; ++t) {
        char label[64];
        snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s', 'v', 'qtype=%s,max_memory=600');", tbl, qtypes[t]);
        ASSERT(exec_sql(db, sql) == SQLITE_OK, "candidate: quantize in several chunks");
        snprintf(label, sizeof(label), "%s on disk", qtypes[t]);
        cf_check_scan(db, "vector_quantize_scan", tbl, label, q);
        cf_check_bound(db, "vector_quantize_scan", tbl, label, q);
        cf_check_id_text(db, "vector_quantize_scan", tbl, label, q);

        snprintf(sql, sizeof(sql), "SELECT vector_quantize_preload('%s', 'v');", tbl);
        ASSERT(exec_sql(db, sql) == SQLITE_OK, "candidate: preload");
        snprintf(label, sizeof(label), "%s preloaded", qtypes[t]);
        cf_check_scan(db, "vector_quantize_scan", tbl, label, q);
        cf_check_bound(db, "vector_quantize_scan", tbl, label, q);
        cf_check_id_text(db, "vector_quantize_scan", tbl, label, q);
        snprintf(sql, sizeof(sql), "SELECT vector_quantize_cleanup('%s', 'v');", tbl);
        exec_sql(db, sql);
    }

    /* a chunk the list cannot touch is never read: a broken one outside the list goes unnoticed */
    snprintf(sql, sizeof(sql), "SELECT vector_quantize('%s', 'v', 'qtype=INT8,max_memory=600');", tbl);
    exec_sql(db, sql);
    exec_sql(db, "UPDATE vector0_tcf_v SET data = x'00' WHERE rowid1 > 150;");
    ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_quantize_scan('tcf', 'v', ?1, 5);", q, &r) != SQLITE_OK,
           "candidate: a scan of every chunk meets the broken chunk");
    ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_quantize_scan('tcf', 'v', ?1, 5) WHERE candidate IN (SELECT id FROM cf_pick WHERE id <= 100);", q, &r) == SQLITE_OK && r.count == 5,
           "candidate: a list below the broken chunk never reads it");
    ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_quantize_scan('tcf', 'v', ?1, 5) WHERE candidate IN (SELECT id FROM cf_pick WHERE id >= 190);", q, &r) != SQLITE_OK,
           "candidate: a list inside the broken chunk reports it");
    snprintf(sql, sizeof(sql), "SELECT vector_quantize_cleanup('%s', 'v');", tbl);
    exec_sql(db, sql);

    /* rowid IN keeps its meaning with k: the top k first, then the list */
    cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 10) WHERE CAST(rowid AS INTEGER) IN (SELECT id FROM cf_pick WHERE id % 2 = 0);", q, &ref);
    ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 10) WHERE rowid IN (SELECT id FROM cf_pick WHERE id % 2 = 0);", q, &r) == SQLITE_OK &&
           cf_same_rows(&r, &ref) && r.count < 10,
           "candidate: rowid IN with k still filters the top k, as before");

    /* in streaming mode rowid IN (and id IN) is taken as a list: the same rows, in its affinity */
    {
        const char *lists[] = {"(SELECT id FROM cf_pick WHERE id % 5 = 1)", "(3, '7', 9.0, NULL, 205, 3)"};
        for (int l = 0; l < 2; ++l) {
            snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE CAST(rowid AS INTEGER) IN %s;", lists[l]);
            cf_run(db, sql, q, &ref);
            snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE rowid IN %s;", lists[l]);
            ASSERT(cf_run(db, sql, q, &r) == SQLITE_OK && ref.count > 0 && cf_same_rows(&r, &ref), "candidate: streaming rowid IN gives the rows SQLite's own filter gives");
            snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE id IN %s;", lists[l]);
            ASSERT(cf_run(db, sql, q, &r) == SQLITE_OK && cf_same_rows(&r, &ref), "candidate: streaming id IN gives the rows SQLite's own filter gives");
        }
    }

    /* a join on rowid is not taken: each mode keeps its rows */
    ASSERT(cf_run(db, "SELECT v.rowid, v.distance FROM cf_pick t JOIN vector_full_scan('tcf', 'v', ?1, 5) v ON v.rowid = t.id;", q, &r) == SQLITE_OK && r.count == 5,
           "candidate: a join on rowid with k gives the top k");
    ASSERT(cf_run(db, "SELECT v.rowid, v.distance FROM cf_pick t JOIN vector_full_scan('tcf', 'v', ?1) v ON v.rowid = t.id;", q, &r) == SQLITE_OK && r.count == CF_ROWS,
           "candidate: a streaming join on rowid gives every row with a vector");
    /* with k, what SQLite never hands the scan is applied to the top k, as API.md says,
       and the form it suggests instead gives the top k among the rows meant */
    {
        const char *after[] = {
            "WHERE candidate NOT IN (SELECT id FROM cf_pick WHERE id % 2 = 0)",
            "WHERE candidate IN (76, 78) OR candidate = 150",
            "WHERE +candidate IN (76, 78, 150)",
            "WHERE candidate + 0 IN (76, 78, 150)",
            "WHERE NOT (candidate = 77)",
        };
        const char *instead[] = {
            "WHERE candidate IN (SELECT id FROM cf_pick WHERE id NOT IN (SELECT id FROM cf_pick WHERE id % 2 = 0))",
            "WHERE candidate IN (76, 78, 150)",
            "WHERE candidate IN (76, 78, 150)",
            "WHERE candidate IN (76, 78, 150)",
            "WHERE candidate IN (SELECT id FROM cf_pick WHERE id != 77)",
        };
        const char *refs[] = {
            "WHERE CAST(rowid AS INTEGER) NOT IN (SELECT id FROM cf_pick WHERE id % 2 = 0)",
            "WHERE CAST(rowid AS INTEGER) IN (76, 78, 150)",
            "WHERE CAST(rowid AS INTEGER) IN (76, 78, 150)",
            "WHERE CAST(rowid AS INTEGER) IN (76, 78, 150)",
            "WHERE CAST(rowid AS INTEGER) != 77",
        };
        const char *names[] = {"NOT IN", "an OR", "+candidate", "candidate + 0", "NOT (candidate = ...)"};
        char msg[256];
        cf_result top, all;
        cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 3);", q, &top);
        for (int i = 0; i < 5; ++i) {
            snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 3) %s;", refs[i]);
            cf_run(db, sql, q, &ref);
            snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 3) %s;", after[i]);
            snprintf(msg, sizeof(msg), "candidate: with k, %s is applied to the top k, so fewer than k rows come back", names[i]);
            ASSERT(cf_run(db, sql, q, &r) == SQLITE_OK && cf_same_rows(&r, &ref) && r.count < 3 && top.count == 3, msg);

            snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) %s ORDER BY distance, rowid;", refs[i]);
            cf_run(db, sql, q, &all);
            snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 3) %s;", instead[i]);
            snprintf(msg, sizeof(msg), "candidate: with k, the list written instead of %s gives the top k", names[i]);
            ASSERT(cf_run(db, sql, q, &r) == SQLITE_OK && cf_is_topk(&r, &all, 3), msg);
        }

        /* a join with the scan forced first: the other table's values cannot reach it */
        cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 5) WHERE CAST(rowid AS INTEGER) IN (SELECT id FROM cf_pick WHERE id % 2 = 0);", q, &ref);
        ASSERT(cf_run(db, "SELECT v.rowid, v.distance FROM vector_full_scan('tcf', 'v', ?1, 5) v CROSS JOIN cf_pick t ON v.candidate = t.id WHERE t.id % 2 = 0;", q, &r) == SQLITE_OK &&
               cf_same_rows(&r, &ref) && r.count < 5,
               "candidate: with k, a CROSS JOIN with the scan first is applied to the top k");

        /* a row value is handed over one value at a time, as a join is */
        cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE CAST(rowid AS INTEGER) IN (SELECT id FROM cf_pick WHERE id % 7 = 3);", q, &all);
        ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 5) WHERE (candidate, 1) IN (SELECT id, 1 FROM cf_pick WHERE id % 7 = 3);", q, &r) == SQLITE_OK &&
               all.count > 5 && cf_same_rows(&r, &all),
               "candidate: with k, a row value scores each listed row alone and returns them all");

        /* text compares as it would with the column: '3' is row 3, as SQLite's filter has it */
        cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE CAST(rowid AS INTEGER) = ' 3 ';", q, &ref);
        ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 5) WHERE candidate = ' 3 ';", q, &r) == SQLITE_OK &&
               ref.count == 1 && cf_same_rows(&r, &ref),
               "candidate: with k, candidate = a text constant matches as against the rowid");
        ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE candidate = ' 3 ';", q, &r) == SQLITE_OK && cf_same_rows(&r, &ref),
               "candidate: streaming, candidate = a text constant matches as against the rowid");
        ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 5) WHERE candidate = '3x';", q, &r) == SQLITE_OK && r.count == 0,
               "candidate: with k, text that is no number matches nothing");

        /* a value known only when the statement runs */
        cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE CAST(rowid AS INTEGER) = 150;", q, &ref);
        ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 5) WHERE candidate = (SELECT max(id) FROM cf_pick WHERE id <= 150);", q, &r) == SQLITE_OK &&
               ref.count == 1 && cf_same_rows(&r, &ref),
               "candidate: with k, candidate = a scalar subquery");
        ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 5) WHERE candidate = abs(-150);", q, &r) == SQLITE_OK && cf_same_rows(&r, &ref),
               "candidate: with k, candidate = an expression");

        /* errors: two conditions SQLite hands over separately, and an IN list SQLite can
           hand over whole only among a statement's first 32 constraints */
        /* SQLite turns an OR of values into an IN list; some versions then also hand over
           each value alone, which is refused. Either way, never other rows */
        cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE CAST(rowid AS INTEGER) IN (76, 78) ORDER BY distance, rowid;", q, &ref);
        {
            int orc = cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 1) WHERE candidate = 76 OR candidate = 78;", q, &r);
            ASSERT(ref.count == 2 && (orc != SQLITE_OK || cf_is_topk(&r, &ref, 1)),
                   "candidate: with k, candidate = a OR candidate = b gives the top k among them or is refused");
        }
        ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE candidate = 76 OR candidate = 78;", q, &r) == SQLITE_OK &&
               ref.count == 2 && cf_same_rows(&r, &ref),
               "candidate: streaming, candidate = a OR candidate = b gives the same rows");
        char many[4096];
        snprintf(many, sizeof(many), "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 5) WHERE");
        for (int i = 0; i < 32; ++i) strcat(many, " distance >= 0 AND");
        strcat(many, " candidate IN (76, 78, 150);");
        ASSERT(cf_run(db, many, q, &r) != SQLITE_OK, "candidate: with k, an IN list after 32 other constraints is refused");
    }
    ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1, 5) WHERE candidate > 10;", q, &r) != SQLITE_OK,
           "candidate: with k, a range on candidate is refused");
    cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE +rowid > 190;", q, &ref);
    ASSERT(cf_run(db, "SELECT rowid, distance FROM vector_full_scan('tcf', 'v', ?1) WHERE candidate > 190;", q, &r) == SQLITE_OK && cf_same_rows(&r, &ref),
           "candidate: streaming, any other constraint on candidate is SQLite's to apply");

    /* the same cursor filtered again with another list (a correlated subquery) */
    ASSERT(cf_run(db, "SELECT p.id, (SELECT count(*) FROM vector_full_scan('tcf', 'v', ?1, 3) WHERE candidate IN (p.id, p.id + 1, p.id + 2, p.id + 3)) "
                      "FROM cf_pick p WHERE p.id IN (1, 100, 198, 199, 207);", q, &r) == SQLITE_OK && r.count == 5 &&
           r.distances[0] == 3 && r.distances[1] == 3 && r.distances[2] == 3 && r.distances[3] == 2 && r.distances[4] == 0,
           "candidate: a list that changes per outer row");

    /* one table, two vector columns, NULL where a model has no vector */
    {
        ASSERT(exec_sql(db, "CREATE TABLE tcf_two (id INTEGER PRIMARY KEY, name TEXT, a BLOB, b BLOB);") == SQLITE_OK, "candidate: two-column table");
        sqlite3_stmt *stmt = NULL;
        sqlite3_prepare_v2(db, "INSERT INTO tcf_two (id, name, a, b) VALUES (?1, 'x', ?2, ?3);", -1, &stmt, NULL);
        for (int i = 1; i <= 60; ++i) {
            float a[CF_DIM], b[3];
            cf_vector(i, a);
            for (int j = 0; j < 3; ++j) b[j] = (float)cos(0.21 * i + j);
            sqlite3_reset(stmt);
            sqlite3_bind_int(stmt, 1, i);
            if (i % 3 != 0) sqlite3_bind_blob(stmt, 2, a, (int)sizeof(a), SQLITE_TRANSIENT); else sqlite3_bind_null(stmt, 2);
            if (i % 4 != 0) sqlite3_bind_blob(stmt, 3, b, (int)sizeof(b), SQLITE_TRANSIENT); else sqlite3_bind_null(stmt, 3);
            sqlite3_step(stmt);
        }
        sqlite3_finalize(stmt);
        exec_sql(db, "SELECT vector_init('tcf_two', 'a', 'type=f32,dimension=4,distance=L2');"
                     "SELECT vector_init('tcf_two', 'b', 'type=f32,dimension=3,distance=COSINE');");

        float qb[3] = {0.2f, -0.4f, 0.9f};
        const char *cols[] = {"a", "b"};
        const float *qs[] = {q, qb};
        const int dims[] = {CF_DIM, 3};
        for (int c = 0; c < 2; ++c) {
            for (int quant = 0; quant < 2; ++quant) {
                const char *fn = quant ? "vector_quantize_scan" : "vector_full_scan";
                char msg[256];
                if (quant) {
                    snprintf(sql, sizeof(sql), "SELECT vector_quantize('tcf_two', '%s', 'qtype=INT8');", cols[c]);
                    exec_sql(db, sql);
                }
                cf_result all2, got2;
                sqlite3_stmt *st = NULL;
                /* every row of the column, and every listed row, with SQLite's own filter */
                const char *wheres[] = {"", "WHERE +rowid IN (SELECT id FROM cf_pick WHERE id % 2 = 0)"};
                const char *claims[] = {"", "WHERE candidate IN (SELECT id FROM cf_pick WHERE id % 2 = 0)"};
                for (int w = 0; w < 2; ++w) {
                    snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('tcf_two', '%s', ?1) %s ORDER BY distance, rowid;", fn, cols[c], wheres[w]);
                    memset(&all2, 0, sizeof(all2));
                    sqlite3_prepare_v2(db, sql, -1, &st, NULL);
                    sqlite3_bind_blob(st, 1, qs[c], dims[c] * (int)sizeof(float), SQLITE_STATIC);
                    while (sqlite3_step(st) == SQLITE_ROW && all2.count < 256) {
                        all2.ids[all2.count] = sqlite3_column_int(st, 0);
                        all2.distances[all2.count++] = sqlite3_column_double(st, 1);
                    }
                    sqlite3_finalize(st);
                    int expect = 0;
                    for (int i = 1; i <= 60; ++i) {
                        int has = (c == 0) ? (i % 3 != 0) : (i % 4 != 0);
                        if (has && (w == 0 || i % 2 == 0)) expect++;
                    }

                    snprintf(sql, sizeof(sql), "SELECT rowid, distance FROM %s('tcf_two', '%s', ?1, 8) %s;", fn, cols[c], claims[w]);
                    memset(&got2, 0, sizeof(got2));
                    sqlite3_prepare_v2(db, sql, -1, &st, NULL);
                    sqlite3_bind_blob(st, 1, qs[c], dims[c] * (int)sizeof(float), SQLITE_STATIC);
                    int rc;
                    while ((rc = sqlite3_step(st)) == SQLITE_ROW && got2.count < 256) {
                        got2.ids[got2.count] = sqlite3_column_int(st, 0);
                        got2.distances[got2.count++] = sqlite3_column_double(st, 1);
                    }
                    sqlite3_finalize(st);
                    snprintf(msg, sizeof(msg), "candidate: column %s, %s, %s: rows without a vector left out", cols[c], quant ? "INT8" : "full scan", w ? "with a list" : "without");
                    ASSERT(all2.count == expect && cf_is_topk(&got2, &all2, 8), msg);
                }
            }
        }
    }

    ASSERT(open_stmt_count(db) == 0, "candidate: no open statements after the candidate tests");
}

/* ---------- Test: a candidate list on a table in an attached database ---------- */

/*
 * candidate reads the rows and chunks it names through its own statements; with sourcedb
 * they name the attached database. main holds a table of the same name, with its own
 * quantized index and metadata and other rows, so a statement that read main would
 * answer from it.
 */
static void test_candidate_sourcedb(void) {
    printf("\n=== Candidate list on an attached database ===\n");

    const char *docs = "CREATE TABLE docs (id INTEGER PRIMARY KEY, v BLOB);";
    const float q[4] = {0.3f, -0.2f, 0.5f, 0.1f};
    char ext[256], mainf[256], sql[512], msg[256];
    long pid = (long)getpid();
    snprintf(ext, sizeof(ext), "/tmp/sqlite_vector_cs_ext_%ld.db", pid);
    snprintf(mainf, sizeof(mainf), "/tmp/sqlite_vector_cs_main_%ld.db", pid);

    /* several chunks in each index; main's rows are other vectors, and 20 more of them */
    ASSERT(sourcedb_make(ext, docs, 1.0f, 40, "qtype=INT8,max_memory=300") == 0, "candidate sourcedb: attached database made");
    ASSERT(sourcedb_make(mainf, docs, -3.0f, 60, "qtype=INT8,max_memory=300") == 0, "candidate sourcedb: main database made, other rows");

    sqlite3 *db = NULL;
    sqlite3_open(mainf, &db);
    sqlite3_vector_init(db, NULL, NULL);
    sourcedb_attach(db, ext, 0);
    ASSERT(sourcedb_init(db) == SQLITE_OK, "candidate sourcedb: vector_init with sourcedb while main has a docs table");

    const char *lists[] = {
        "(2, 39, 45, 58)",                  /* a short list read row by row, two rows only main has */
        "(5, 6, 7, 8, 9, 10, 41, 42)",      /* a dense one read as a range */
        "(17)",                             /* one value */
    };
    const char *list_names[] = {"a short list", "a dense list", "one value"};
    const char *forms[] = {
        "SELECT id, distance FROM %s('docs', 'v', ?1, 3) WHERE candidate IN %s;",
        "SELECT id, distance FROM %s('docs', 'v', ?1) WHERE candidate IN %s ORDER BY distance, id;",
    };
    const char *form_names[] = {"top-3", "streaming"};
    for (int mode = 0; mode < 3; ++mode) {
        const char *fn = mode == 0 ? "vector_full_scan" : "vector_quantize_scan";
        const char *mode_name = mode == 0 ? "full scan" : mode == 1 ? "INT8 on disk" : "INT8 preloaded";
        if (mode == 2) ASSERT(exec_sql(db, "SELECT vector_quantize_preload('docs', 'v');") == SQLITE_OK, "candidate sourcedb: preload from extdb");
        for (int l = 0; l < 3; ++l) {
            for (int f = 0; f < 2; ++f) {
                scan_result want, got;
                snprintf(sql, sizeof(sql), forms[f], fn, lists[l]);
                int rc = sourcedb_reference(ext, sql, q, &want);
                snprintf(msg, sizeof(msg), "candidate sourcedb: %s, %s over %s reads extdb", mode_name, form_names[f], list_names[l]);
                ASSERT(rc == SQLITE_OK && sourcedb_scan(db, sql, q, &got) == SQLITE_OK && sourcedb_same(&got, &want), msg);
            }
        }
    }

    /* once the attached database is gone, main's table of the same name is not read instead */
    scan_result none;
    exec_sql(db, "DETACH extdb;");
    ASSERT(sourcedb_scan(db, "SELECT id, distance FROM vector_full_scan('docs', 'v', ?1, 3) WHERE candidate IN (2, 39, 45, 58);", q, &none) != SQLITE_OK,
           "candidate sourcedb: after DETACH the list is refused, not read from main");
    sqlite3_close(db);
    unlink(ext); unlink(mainf);
}

/* ---------- Main ---------- */

int main(void) {
    sqlite3 *db;
    int rc = sqlite3_open(":memory:", &db);
    if (rc != SQLITE_OK) {
        printf("FAIL: cannot open :memory: database\n");
        return 1;
    }

    /* Initialize the vector extension */
    char *errmsg = NULL;
    rc = sqlite3_vector_init(db, &errmsg, NULL);
    if (rc != SQLITE_OK) {
        printf("FAIL: sqlite3_vector_init returned %d: %s\n", rc, errmsg ? errmsg : "");
        sqlite3_close(db);
        return 1;
    }

    /* 1. Basics */
    test_basics(db);

    /* 2. vector_full_scan — float types × all distances */
    printf("\n=== vector_full_scan ===\n");
    {
        const char *float_types[] = {"f32", "f16", "bf16"};
        const char *distances[]   = {"L2", "SQUARED_L2", "COSINE", "DOT", "L1"};

        for (int t = 0; t < 3; t++) {
            for (int d = 0; d < 5; d++) {
                test_full_scan(db, float_types[t], distances[d],
                               4, float_vecs, float_nvecs, float_query);
            }
        }

        /* Integer types */
        const char *int_types[] = {"i8", "u8"};
        for (int t = 0; t < 2; t++) {
            for (int d = 0; d < 5; d++) {
                test_full_scan(db, int_types[t], distances[d],
                               4, int_vecs, int_nvecs, int_query);
            }
        }

        /* BIT — only HAMMING */
        test_full_scan(db, "bit", "HAMMING", 8, bit_vecs, bit_nvecs, bit_query);
    }

    /* 3. vector_quantize_scan — all vector types × quantization types */
    printf("\n=== vector_quantize_scan ===\n");
    {
        const char *qtypes[] = {"UINT8", "INT8", "1BIT"};

        /* Float types */
        const char *float_types[] = {"f32", "f16", "bf16"};
        for (int t = 0; t < 3; t++) {
            for (int q = 0; q < 3; q++) {
                test_quantize_scan(db, float_types[t], qtypes[q],
                                   4, float_vecs, float_nvecs, float_query);
            }
        }

        /* Integer types */
        const char *int_types[] = {"i8", "u8"};
        for (int t = 0; t < 2; t++) {
            for (int q = 0; q < 3; q++) {
                test_quantize_scan(db, int_types[t], qtypes[q],
                                   4, int_vecs, int_nvecs, int_query);
            }
        }

        /* BIT — quantize with 1BIT */
        test_quantize_scan(db, "bit", "1BIT", 8, bit_vecs, bit_nvecs, bit_query);
    }

    test_turboquant(db);
    test_turboquant_edge_dimensions(db);
    test_turboquant_reopen();

    /* 4. Streaming ORDER BY (regression test for issue #43) */
    printf("\n=== Streaming ORDER BY ===\n");
    {
        /*
         * Regression test: vector_full_scan_stream with ORDER BY + LIMIT
         * must return results sorted by distance.  A bug in vFullScanBestIndex
         * caused orderByConsumed=1 even in streaming mode, so SQLite skipped
         * sorting and returned rows in table order.
         *
         * We insert vectors in REVERSE distance order (farthest first) so
         * that table-order != distance-order, exposing the bug.
         */
        const char *tbl = "tfs_stream_order";
        const char *vecs_ordered[] = {
            "[10.0, 0.0, 0.0, 0.0]",   /* id 1: far   */
            "[0.0, 10.0, 0.0, 0.0]",   /* id 2: far   */
            "[5.0, 5.0, 0.0, 0.0]",    /* id 3: far   */
            "[2.0, 0.0, 0.0, 0.0]",    /* id 4: mid   */
            "[1.0, 1.0, 0.0, 0.0]",    /* id 5: mid   */
            "[0.6, 0.6, 0.6, 0.6]",    /* id 6: close */
            "[0.4, 0.4, 0.4, 0.4]",    /* id 7: close */
            "[0.5, 0.5, 0.5, 0.5]",    /* id 8: exact */
            "[0.3, 0.3, 0.3, 0.3]",    /* id 9: close */
            "[0.7, 0.7, 0.7, 0.7]",    /* id 10: close */
        };
        const char *qvec = "[0.5, 0.5, 0.5, 0.5]";

        if (setup_table(db, tbl, "f32", "L2", 4, vecs_ordered, 10) == 0) {
            /* Helper callback: distance is column 0 in these queries */
            struct { int count; double distances[64]; } r;

            /* vector_full_scan_stream + JOIN + ORDER BY distance LIMIT */
            {
                memset(&r, 0, sizeof(r));
                char sql[1024];
                snprintf(sql, sizeof(sql),
                    "SELECT vss.distance, t.id"
                    " FROM \"%s\" t"
                    " INNER JOIN vector_full_scan_stream('%s', 'v', vector_as_f32('%s'))"
                    "   AS vss ON vss.rowid = t.id"
                    " ORDER BY vss.distance LIMIT 5;",
                    tbl, tbl, qvec);
                char *err = NULL;
                rc = sqlite3_exec(db, sql, scan_cb_col0, &r, &err);
                ASSERT(rc == SQLITE_OK, "stream+JOIN+ORDER BY executes");
                if (err) { printf("  err: %s\n", err); sqlite3_free(err); }

                ASSERT(r.count == 5, "stream+JOIN+ORDER BY returns 5 rows");

                int sorted = 1;
                for (int i = 1; i < r.count; i++) {
                    if (r.distances[i] < r.distances[i - 1]) sorted = 0;
                }
                ASSERT(sorted, "stream+JOIN+ORDER BY distances sorted");
                ASSERT(r.distances[0] < 0.01, "stream+JOIN+ORDER BY closest is ~0");
            }

            /* vector_full_scan (no k, streaming) + ORDER BY distance LIMIT */
            {
                memset(&r, 0, sizeof(r));
                char sql[1024];
                snprintf(sql, sizeof(sql),
                    "SELECT distance, rowid"
                    " FROM vector_full_scan_stream('%s', 'v', vector_as_f32('%s'))"
                    " ORDER BY distance LIMIT 5;",
                    tbl, qvec);
                char *err = NULL;
                rc = sqlite3_exec(db, sql, scan_cb_col0, &r, &err);
                ASSERT(rc == SQLITE_OK, "stream+ORDER BY executes");
                if (err) { printf("  err: %s\n", err); sqlite3_free(err); }

                ASSERT(r.count == 5, "stream+ORDER BY returns 5 rows");

                int sorted = 1;
                for (int i = 1; i < r.count; i++) {
                    if (r.distances[i] < r.distances[i - 1]) sorted = 0;
                }
                ASSERT(sorted, "stream+ORDER BY distances sorted");
                ASSERT(r.distances[0] < 0.01, "stream+ORDER BY closest is ~0");
            }
        }
    }

    /* 5. Backward-compat aliases */
    printf("\n=== Backward-compat aliases ===\n");
    {
        /* Set up a table for alias tests */
        const char *tbl = "tfs_alias";
        if (setup_table(db, tbl, "f32", "L2", 4, float_vecs, float_nvecs) == 0) {
            /* vector_full_scan_stream */
            {
                scan_result r = {0};
                char sql[512];
                snprintf(sql, sizeof(sql),
                         "SELECT id, distance FROM vector_full_scan_stream('%s', 'v', vector_as_f32('%s')) LIMIT 3;",
                         tbl, float_query);
                char *err = NULL;
                rc = sqlite3_exec(db, sql, scan_cb, &r, &err);
                ASSERT(rc == SQLITE_OK, "vector_full_scan_stream alias works");
                if (err) { printf("  err: %s\n", err); sqlite3_free(err); }
                ASSERT(r.count > 0, "vector_full_scan_stream returns rows");
            }

            /* vector_quantize_scan_stream */
            {
                char sql[512];
                snprintf(sql, sizeof(sql),
                         "SELECT vector_quantize('%s', 'v');", tbl);
                exec_sql(db, sql);

                scan_result r = {0};
                snprintf(sql, sizeof(sql),
                         "SELECT id, distance FROM vector_quantize_scan_stream('%s', 'v', vector_as_f32('%s')) LIMIT 3;",
                         tbl, float_query);
                char *err = NULL;
                rc = sqlite3_exec(db, sql, scan_cb, &r, &err);
                ASSERT(rc == SQLITE_OK, "vector_quantize_scan_stream alias works");
                if (err) { printf("  err: %s\n", err); sqlite3_free(err); }
                ASSERT(r.count > 0, "vector_quantize_scan_stream returns rows");
            }
        }
    }


    /* 5. distance functions */
    printf("\n=== distance_functions ===\n");
    {
        test_distance_functions_float(db);
        test_distance_functions_int(db);
        test_distance_functions_hamming(db);
    }

    /* 6. malformed input and failure paths */
    test_malformed_input(db);

    /* 7. a table in an attached database */
    test_sourcedb();

    /* 8. a candidate list scored before the top k */
    test_candidate_filter(db);

    /* 9. a candidate list on a table in an attached database */
    test_candidate_sourcedb();


    sqlite3_close(db);

    /* Summary */
    printf("\n========================================\n");
    printf("Results: %d passed, %d failed\n", passes, failures);
    printf("========================================\n");

    return failures > 0 ? 1 : 0;
}
