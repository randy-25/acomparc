#include "projection.h"
#include "requantization.h"

// Independent small-matrix and mode-2 check, with partial tiles and odd tails.
static uint32_t state = 0x5a17c0de;
static uint32_t draw(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
static int8_t sample(void) { return (int32_t)(draw() & 255u) - 128; }
static _Alignas(64) int8_t a[12*23], w[12*23], y[145];
static _Alignas(64) int32_t acc[145];
int main(void) {
    for (int test = 0; test < 64; ++test) {
        int m = 1 + draw()%12;
        int n = 1 + draw()%12;
        int k = 1 + draw()%23;
        int zp = sample();
        int out_zp = sample();
        for (int i=0; i<m*k; ++i) a[i] = sample();
        for (int i=0; i<n*k; ++i) w[i] = sample();
        acc[m*n] = 1234567;
        y[m*n] = 43;
        projection_accumulate_i8(a, w, NULL, acc, m, k, n, zp);
        requantize_i32_to_i8(acc, y, m*n, 12345, 23, out_zp);
        if (acc[m*n] != 1234567 || y[m*n] != 43) return 1;
        for (int i=0; i<m*n; ++i) {
            int32_t sum = 0;
            for (int j=0; j<k; ++j)
                sum += (a[(i/n)*k+j]-zp)*w[(i%n)*k+j];
            int64_t v = ((sum*INT64_C(12345) + (1<<22)) >> 23) + out_zp;
            if (acc[i] != sum || y[i] != (v < -128 ? -128 : v > 127 ? 127 : v)) return 1;
        }
    }
    return 0;
}
