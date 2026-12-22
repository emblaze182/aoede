/* A plugin for qemu 7.2's user mode: counts the instructions of a 32-bit ARM
 * program between marks, which are its calls of getppid
 * (`crates/aoede/examples/frames.rs`): the first half of the spans is encoding,
 * the second decoding. Built and run by `./run arm`. The declarations are
 * those of qemu's plugin interface, version 1, whose header the
 * distribution does not ship. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t id_t_; typedef struct info info_t; struct tb; struct insn;
__attribute__((visibility("default"))) int qemu_plugin_version = 1;
void qemu_plugin_register_vcpu_tb_trans_cb(id_t_, void (*)(id_t_, struct tb *));
size_t qemu_plugin_tb_n_insns(const struct tb *);
struct insn *qemu_plugin_tb_get_insn(const struct tb *, size_t);
const char *qemu_plugin_insn_symbol(const struct insn *);
void qemu_plugin_register_vcpu_tb_exec_inline(struct tb *, int, void *, uint64_t);
void qemu_plugin_register_vcpu_syscall_cb(id_t_, void (*)(id_t_, unsigned, int64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t));
void qemu_plugin_register_atexit_cb(id_t_, void (*)(id_t_, void *), void *);
static uint64_t total, begun, *spans; static size_t n_spans, cap; static int inside, functions;
struct block { uint64_t runs, before, kept; char *name; struct block *next; };
static struct block *blocks;
static void trans(id_t_ id, struct tb *tb) {
    size_t n = qemu_plugin_tb_n_insns(tb);
    struct block *b = calloc(1, sizeof *b);
    const char *s = qemu_plugin_insn_symbol(qemu_plugin_tb_get_insn(tb, 0));
    b->name = strdup(s ? s : "?"); b->next = blocks; blocks = b;
    qemu_plugin_register_vcpu_tb_exec_inline(tb, 0, &total, n);
    qemu_plugin_register_vcpu_tb_exec_inline(tb, 0, &b->runs, n);
}
static void sys(id_t_ id, unsigned v, int64_t num, uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t f, uint64_t g, uint64_t h) {
    if (num != 64) return; /* getppid on 32-bit ARM */
    /* What ran outside the marks does not count for its function. */
    for (struct block *b_ = blocks; b_; b_ = b_->next)
        if (inside) b_->kept += b_->runs - b_->before;
        else b_->before = b_->runs;
    if (inside) {
        if (n_spans == cap) spans = realloc(spans, (cap = cap ? 2 * cap : 4096) * 8);
        spans[n_spans++] = total - begun;
    }
    inside = !inside; begun = total;
}
static int up(const void *a, const void *b) { uint64_t x = *(uint64_t *)a, y = *(uint64_t *)b; return (x > y) - (x < y); }
static int down(const void *a, const void *b) { return up(b, a); }
static void show(const char *what, uint64_t *s, size_t n) {
    uint64_t sum = 0; for (size_t i = 0; i < n; i++) sum += s[i];
    qsort(s, n, 8, up);
    fprintf(stderr, "%s: thousand instructions a frame: mean %.0f, median %.0f, p99 %.0f, max %.0f\n", what, sum / 1e3 / n, s[n / 2] / 1e3, s[n * 99 / 100] / 1e3, s[n - 1] / 1e3);
}
struct sum { uint64_t runs; char *name; };
static void done(id_t_ id, void *p) {
    show("encode", spans, n_spans / 2); show("decode", spans + n_spans / 2, n_spans - n_spans / 2);
    static struct sum sums[4096]; size_t n = 0; uint64_t inner = 0;
    for (struct block *b = blocks; b; b = b->next) {
        size_t i = 0; while (i < n && strcmp(sums[i].name, b->name)) i++;
        if (i == n) { if (n == 4095) continue; sums[n++].name = b->name; }
        sums[i].runs += b->kept;
        inner += b->kept;
    }
    qsort(sums, n, sizeof *sums, down);
    for (size_t i = 0; i < n && i < functions; i++) fprintf(stderr, "  %5.1f %%  %s\n", 100.0 * sums[i].runs / inner, sums[i].name);
}
__attribute__((visibility("default"))) int qemu_plugin_install(id_t_ id, const info_t *info, int argc, char **argv) {
    /* functions=N shows the N functions that cost most. */
    for (int i = 0; i < argc; i++) if (!strncmp(argv[i], "functions=", 10)) functions = atoi(argv[i] + 10);
    qemu_plugin_register_vcpu_tb_trans_cb(id, trans);
    qemu_plugin_register_vcpu_syscall_cb(id, sys);
    qemu_plugin_register_atexit_cb(id, done, 0);
    return 0;
}
