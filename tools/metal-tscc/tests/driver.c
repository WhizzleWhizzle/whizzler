#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "tree_sitter/api.h"

extern const TSLanguage *TS_LANG_FN(void);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static char *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "driver: failed to open %s\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) {
        fclose(f);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t n = fread(buf, 1, (size_t)sz, f);
    buf[n] = '\0';
    fclose(f);
    *out_len = n;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <source_file> [--bench N] [--stats]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    int bench_iters = 0;
    int stats_only = 0;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) {
            bench_iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--stats") == 0) {
            stats_only = 1;
        }
    }

    size_t len = 0;
    char *src = read_entire_file(path, &len);
    if (!src) return 1;

    TSParser *parser = ts_parser_new();
    const TSLanguage *lang = TS_LANG_FN();
    if (!ts_parser_set_language(parser, lang)) {
        fprintf(stderr, "driver: ts_parser_set_language failed (abi_version=%u)\n",
                ts_language_abi_version(lang));
        free(src);
        ts_parser_delete(parser);
        return 3;
    }

    if (bench_iters > 0) {
        // Warmup
        TSTree *warm = ts_parser_parse_string(parser, NULL, src, (uint32_t)len);
        if (!warm) { fprintf(stderr, "driver: parse returned NULL\n"); return 4; }
        TSNode root = ts_tree_root_node(warm);
        bool has_err = ts_node_has_error(root);
        uint32_t child_cnt = ts_node_child_count(root);
        ts_tree_delete(warm);

        double best_ms = 1e18;
        double sum_ms = 0.0;
        for (int it = 0; it < bench_iters; ++it) {
            double t0 = now_ms();
            TSTree *tree = ts_parser_parse_string(parser, NULL, src, (uint32_t)len);
            double dt = now_ms() - t0;
            if (!tree) { fprintf(stderr, "driver: parse returned NULL\n"); return 4; }
            ts_tree_delete(tree);
            if (dt < best_ms) best_ms = dt;
            sum_ms += dt;
        }
        printf("BENCH bytes=%zu iters=%d best_ms=%.4f avg_ms=%.4f has_error=%d children=%u\n",
               len, bench_iters, best_ms, sum_ms / (double)bench_iters, (int)has_err, child_cnt);
    } else {
        TSTree *tree = ts_parser_parse_string(parser, NULL, src, (uint32_t)len);
        if (!tree) {
            fprintf(stderr, "driver: ts_parser_parse_string returned NULL\n");
            free(src);
            ts_parser_delete(parser);
            return 4;
        }
        TSNode root = ts_tree_root_node(tree);
        if (stats_only) {
            printf("STATS bytes=%zu abi=%u syms=%u fields=%u has_error=%d root=%s children=%u\n",
                   len,
                   ts_language_abi_version(lang),
                   ts_language_symbol_count(lang),
                   ts_language_field_count(lang),
                   (int)ts_node_has_error(root),
                   ts_node_type(root),
                   ts_node_child_count(root));
        } else {
            char *sexp = ts_node_string(root);
            if (!sexp) {
                fprintf(stderr, "driver: ts_node_string returned NULL\n");
                return 5;
            }
            puts(sexp);
            free(sexp);
        }
        ts_tree_delete(tree);
    }

    ts_parser_delete(parser);
    free(src);
    return 0;
}
