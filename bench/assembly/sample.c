// Optional, separate profiling run of our own single-threaded kernel driver.
// Store instruction addresses only. Never allocate or print from a signal handler.
#define _GNU_SOURCE
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/time.h>
#include <sys/ucontext.h>

enum { capacity = 16384 };
static _Atomic(uintptr_t) pcs[capacity];
static volatile sig_atomic_t used;
_Static_assert(__atomic_always_lock_free(sizeof(uintptr_t), 0), "requires lock-free PC stores");

static void record_pc(int sig, siginfo_t *info, void *context) {
    (void)sig;
    (void)info;
    ucontext_t *u = context;
#if defined(__APPLE__) && defined(__aarch64__)
    uintptr_t pc = u->uc_mcontext->__ss.__pc;
#elif defined(__APPLE__) && defined(__x86_64__)
    uintptr_t pc = u->uc_mcontext->__ss.__rip;
#elif defined(__linux__) && defined(__x86_64__)
    uintptr_t pc = u->uc_mcontext.gregs[REG_RIP];
#elif defined(__linux__) && defined(__aarch64__)
    uintptr_t pc = u->uc_mcontext.pc;
#else
#error Unsupported context for sampling. Run the benchmark with --sample-ms 0.
#endif
    if (used < capacity) {
        atomic_store_explicit(&pcs[used], pc, memory_order_relaxed);
        used++;
    }
}

int start_profile(void) {
    struct sigaction action = {0};
    action.sa_sigaction = record_pc;
    action.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGPROF, &action, NULL) != 0) return -1;
    struct itimerval timer = {{0, 997}, {0, 997}};
    return setitimer(ITIMER_PROF, &timer, NULL);
}

int finish_profile(uintptr_t base) {
    struct itimerval off = {0};
    if (setitimer(ITIMER_PROF, &off, NULL) != 0) return -1;
    if (signal(SIGPROF, SIG_IGN) == SIG_ERR) return -1;
    for (int i = 0; i < used; i++) {
        uintptr_t pc = atomic_load_explicit(&pcs[i], memory_order_relaxed);
        printf("%llu\n", (unsigned long long)(pc - base));
    }
    return used;
}
