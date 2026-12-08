#include "bench.h"
_Static_assert(sizeof(Row) == 48, "Assembly result layout");
_Static_assert(sizeof(Results) == (6 + ROW_COUNT*6)*8, "Assembly result layout");
static const size_t sizes[SIZE_COUNT] = {0, 1, 2, 3, 16, 64, 257, 1024};
static const Kernel kernels[3] = {requant_c, requant_scalar, requant_p2};
static int8_t output[MAX_N + 16] __attribute__((aligned(64)));

static void prepare(size_t n) {
    for (size_t i = 0; i < n+16; ++i) output[i] = (int8_t)0xa5;
}
static int mismatch(uint64_t row, uint64_t index, uint64_t expected, uint64_t actual) {
    selfcheck_record[0] = 2;
    selfcheck_record[1] = row;
    selfcheck_record[2] = (uint64_t)(uintptr_t)(output+index);
    selfcheck_record[3] = expected;
    selfcheck_record[4] = actual;
    return 1;
}
static int verify(size_t n, unsigned mode_index, uint64_t row) {
    for (size_t i = 0; i < n; ++i)
        if (output[i+8] != bench_expected[mode_index][i])
            return mismatch(row,i+8,(uint8_t)bench_expected[mode_index][i],(uint8_t)output[i+8]);
    for (size_t i = 0; i < 8; ++i) {
        if ((uint8_t)output[i] != 0xa5)
            return mismatch(row,i,0xa5,(uint8_t)output[i]);
        if ((uint8_t)output[n+8+i] != 0xa5)
            return mismatch(row,n+8+i,0xa5,(uint8_t)output[n+8+i]);
    }
    return 0;
}
static void save(unsigned index, uint64_t mode, size_t n, unsigned backend, unsigned sample, Timing t) {
    volatile Row *r = &begin_signature.data[index];
    r->mode=mode; r->n=n; r->backend=backend; r->sample=sample;
    r->cycles=t.cycles; r->instructions=t.instructions;
}

int bench_main(void) {
    Timing timing;
    unsigned row = 0;
    // Report the same timer/call/return boundary with an empty function.
    bench_measure(bench_empty, bench_input, output+8, 0, &bench_params[0], &timing);
    for (unsigned sample = 0; sample < SAMPLES; ++sample) {
        bench_measure(bench_empty, bench_input, output+8, 0, &bench_params[0], &timing);
        save(row++,0,0,3,sample,timing);
    }
    for (unsigned mode = 0; mode < 2; ++mode) {
        for (unsigned size = 0; size < SIZE_COUNT; ++size) {
            const size_t n = sizes[size];
            for (unsigned backend = 0; backend < 3; ++backend) {
                // One identical-path warmup, verified before timing samples.
                prepare(n);
                bench_measure(kernels[backend],bench_input,output+8,n,&bench_params[mode],&timing);
                if (verify(n,mode,row)) return 1;
                for (unsigned sample = 0; sample < SAMPLES; ++sample) {
                    prepare(n);
                    bench_measure(kernels[backend],bench_input,output+8,n,&bench_params[mode],&timing);
                    if (verify(n,mode,row)) return 1;
                    save(row++,bench_params[mode].mode,n,backend,sample,timing);
                }
            }
        }
    }
    if (row != ROW_COUNT) return mismatch(row,0,ROW_COUNT,row);
    begin_signature.verified = 1;
    selfcheck_record[1] = row;
    selfcheck_record[0] = 1;
    return 0;
}
