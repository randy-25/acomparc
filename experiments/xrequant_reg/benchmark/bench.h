#ifndef XREQR_BENCH_H
#define XREQR_BENCH_H
#include <stdint.h>
#include <stddef.h>
#define MAX_N 1024
#define SAMPLES 3
#define SIZE_COUNT 8
#define ROW_COUNT (2 * SIZE_COUNT * 3 * SAMPLES + SAMPLES)
#define BENCH_MAGIC UINT64_C(0x58525142454e4331)
typedef struct {
    uint32_t mode, shift;
    int64_t multiplier;
    int32_t zin, zout;
} Params;
typedef struct { uint64_t cycles, instructions; } Timing;
typedef struct { uint64_t mode, n, backend, sample, cycles, instructions; } Row;
typedef struct {
    uint64_t magic, version, rows, row_words, verified, samples;
    Row data[ROW_COUNT];
} Results;
typedef void (*Kernel)(const int32_t *, int8_t *, size_t, const Params *);
extern const int32_t bench_input[MAX_N];
extern const int8_t bench_expected[2][MAX_N];
extern const Params bench_params[2];
extern volatile Results begin_signature;
extern volatile uint64_t selfcheck_record[5];
void requant_c(const int32_t *, int8_t *, size_t, const Params *);
void requant_scalar(const int32_t *, int8_t *, size_t, const Params *);
void requant_p2(const int32_t *, int8_t *, size_t, const Params *);
void bench_empty(const int32_t *, int8_t *, size_t, const Params *);
void bench_measure(Kernel, const int32_t *, int8_t *, size_t, const Params *, Timing *);
#endif
