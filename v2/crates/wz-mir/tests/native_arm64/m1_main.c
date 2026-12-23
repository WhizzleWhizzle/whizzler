#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#define DECL(n) uint64_t n(uint64_t, uint64_t);
DECL(m1_i8) DECL(m1_u8) DECL(m1_i16) DECL(m1_u16) DECL(m1_i32) DECL(m1_u32) DECL(m1_i64) DECL(m1_u64)
DECL(m1_i128) DECL(m1_u128) DECL(m1_isize) DECL(m1_wide) DECL(m1_gcd)
__int128 m1_i128_pass(__int128, unsigned __int128);
uint64_t m1_sum(uint64_t); uint32_t m1_collatz(uint64_t);
int32_t m1_narrow(uint8_t, int8_t, uint16_t, int16_t, bool);
int8_t m1_ret_i8(int32_t); bool m1_ret_bool(int32_t);
typedef uint64_t (*f2)(uint64_t, uint64_t);
int main(void) {
    static const uint64_t in[] = {0, 1, 2, 3, 7, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000ull,
        0xffffffffull, 0x7fffffffffffffffull, 0x8000000000000000ull, 0xffffffffffffffffull, 0x123456789abcdef0ull,
        0xfedcba9876543210ull, 1000003, 65599, 0xdeadbeefull};
    const unsigned n = sizeof in / sizeof in[0];
    f2 fs[] = {m1_i8, m1_u8, m1_i16, m1_u16, m1_i32, m1_u32, m1_i64, m1_u64, m1_i128, m1_u128, m1_isize, m1_wide, m1_gcd};
    const char *names[] = {"i8","u8","i16","u16","i32","u32","i64","u64","i128","u128","isize","wide","gcd"};
    for (unsigned f = 0; f < sizeof fs / sizeof fs[0]; f++) {
        uint64_t acc = 0;
        for (unsigned i = 0; i < n; i++)
            for (unsigned j = 0; j < n; j++) {
                uint64_t r = fs[f](in[i], in[j]);
                acc = (acc ^ r) * 0x100000001b3ull + (r >> 7);
                if (j == i) printf("%s(%llx,%llx)=%llx\n", names[f], (unsigned long long)in[i], (unsigned long long)in[j], (unsigned long long)r);
            }
        printf("%s acc=%llx\n", names[f], (unsigned long long)acc);
    }
    __int128 p = m1_i128_pass(-(((__int128)1) << 100) + 12345, ((unsigned __int128)0xabcdef) << 70);
    printf("i128 %llx %llx\n", (unsigned long long)(p >> 64), (unsigned long long)p);
    printf("sum %llu %llu\n", (unsigned long long)m1_sum(0), (unsigned long long)m1_sum(100000));
    printf("collatz %u %u\n", m1_collatz(27), m1_collatz(837799));
    printf("narrow %d %d\n", m1_narrow(200, -100, 60000, -30000, true), m1_narrow(1, 2, 3, 4, false));
    printf("ret8 %d %d %d\n", m1_ret_i8(100), m1_ret_i8(-77), (int)m1_ret_bool(4) + 2 * (int)m1_ret_bool(5));
    return 0;
}
