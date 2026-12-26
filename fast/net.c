/* The network of net.py with the same arithmetic in the same order, only faster. fast/check.py compares the two bit for bit.

   Last 24 digits, one-hot -> 256 ReLU -> 10, Adam. Every sum is taken in the order in which numpy and OpenBLAS take it
   on a CPU with AVX-512. The neurons are kept in 16 tiles of 16, so that one tile and its gradient fit into the first
   cache, and work that would only add zeros is skipped. That helps a lot here, because the neurons go silent.

   One net at a time per process. Needs a CPU with AVX2 and FMA, uses AVX-512 if the compiler may.

   Windows:  zig cc -O3 -march=native -ffp-contract=off -shared -o net.dll net.c
   Linux:    gcc -O3 -march=native -ffp-contract=off -shared -fPIC -o net.so net.c */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define ALIGNED __attribute__((aligned(64)))
#define INLINE static inline __attribute__((always_inline))

/* ---- sixteen floats at a time ---- */

#ifdef __AVX512F__
typedef __m512 V;
typedef __m512i I;
INLINE V load(const float *p) { return _mm512_loadu_ps(p); }
INLINE void store(float *p, V x) { _mm512_storeu_ps(p, x); }
INLINE V all(float x) { return _mm512_set1_ps(x); }
INLINE V add(V x, V y) { return _mm512_add_ps(x, y); }
INLINE V sub(V x, V y) { return _mm512_sub_ps(x, y); }
INLINE V mul(V x, V y) { return _mm512_mul_ps(x, y); }
INLINE V over(V x, V y) { return _mm512_div_ps(x, y); }
INLINE V root(V x) { return _mm512_sqrt_ps(x); }
INLINE V fused(V x, V y, V z) { return _mm512_fmadd_ps(x, y, z); } /* x * y + z, rounded once */
INLINE unsigned fires(V x) { return _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GT_OQ); } /* one bit for each number above 0 */
INLINE V where(V x, V y) { return _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GT_OQ), y); } /* y where x is above 0, else 0 */
INLINE int none(V x, V y) { __m512i b = _mm512_or_si512(_mm512_castps_si512(x), _mm512_castps_si512(y)); return !_mm512_test_epi32_mask(b, b); } /* both all zero */
INLINE I loadi(const int32_t *p) { return _mm512_loadu_si512(p); }
INLINE void storei(int32_t *p, I x) { _mm512_storeu_si512(p, x); }
INLINE I tally(I n, V x) { return _mm512_mask_add_epi32(n, _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GT_OQ), n, _mm512_set1_epi32(1)); } /* + 1 where x is above 0 */
INLINE V scale(V x, V k) { /* x * 2^k in two steps, so that it is rounded once even below 1e-38; 0 under 2^-150 */
    __m512i n = _mm512_max_epi32(_mm512_cvtps_epi32(k), _mm512_set1_epi32(-200)), a = _mm512_srai_epi32(n, 1), b = _mm512_sub_epi32(n, a), o = _mm512_set1_epi32(127);
    x = _mm512_mul_ps(x, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(a, o), 23)));
    return _mm512_mul_ps(x, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(b, o), 23)));
}
#else
typedef struct { __m256 a, b; } V;
typedef struct { __m256i a, b; } I;
#define BOTH(f) (V){f(x.a, y.a), f(x.b, y.b)}
INLINE __m256 above(__m256 x) { return _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ); }
INLINE V load(const float *p) { return (V){_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8)}; }
INLINE void store(float *p, V x) { _mm256_storeu_ps(p, x.a); _mm256_storeu_ps(p + 8, x.b); }
INLINE V all(float x) { return (V){_mm256_set1_ps(x), _mm256_set1_ps(x)}; }
INLINE V add(V x, V y) { return BOTH(_mm256_add_ps); }
INLINE V sub(V x, V y) { return BOTH(_mm256_sub_ps); }
INLINE V mul(V x, V y) { return BOTH(_mm256_mul_ps); }
INLINE V over(V x, V y) { return BOTH(_mm256_div_ps); }
INLINE V root(V x) { return (V){_mm256_sqrt_ps(x.a), _mm256_sqrt_ps(x.b)}; }
INLINE V fused(V x, V y, V z) { return (V){_mm256_fmadd_ps(x.a, y.a, z.a), _mm256_fmadd_ps(x.b, y.b, z.b)}; }
INLINE unsigned fires(V x) { return (unsigned)_mm256_movemask_ps(above(x.a)) | (unsigned)_mm256_movemask_ps(above(x.b)) << 8; }
INLINE V where(V x, V y) { return (V){_mm256_and_ps(above(x.a), y.a), _mm256_and_ps(above(x.b), y.b)}; }
INLINE int none(V x, V y) {
    __m256i b = _mm256_castps_si256(_mm256_or_ps(_mm256_or_ps(x.a, x.b), _mm256_or_ps(y.a, y.b)));
    return _mm256_testz_si256(b, b);
}
INLINE I loadi(const int32_t *p) { return (I){_mm256_loadu_si256((const __m256i *)p), _mm256_loadu_si256((const __m256i *)(p + 8))}; }
INLINE void storei(int32_t *p, I x) { _mm256_storeu_si256((__m256i *)p, x.a); _mm256_storeu_si256((__m256i *)(p + 8), x.b); }
INLINE I tally(I n, V x) { return (I){_mm256_sub_epi32(n.a, _mm256_castps_si256(above(x.a))), _mm256_sub_epi32(n.b, _mm256_castps_si256(above(x.b)))}; }
INLINE __m256 half(__m256 x, __m256 k) {
    __m256i n = _mm256_max_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(-200)), a = _mm256_srai_epi32(n, 1), b = _mm256_sub_epi32(n, a), o = _mm256_set1_epi32(127);
    x = _mm256_mul_ps(x, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(a, o), 23)));
    return _mm256_mul_ps(x, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(b, o), 23)));
}
INLINE V scale(V x, V k) { return (V){half(x.a, k.a), half(x.b, k.b)}; }
#endif

/* e^x for x <= 0 the way numpy does it for 32-bit floats: take out the power of two, then a ratio of two polynomials. */
INLINE V power(V x) {
    V magic = all(0x1.8p23f), k = sub(add(mul(x, all(1.442695040888963407f)), magic), magic); /* k = x / ln 2, rounded */
    V r = fused(k, all(-1.42860677e-6f), fused(k, all(-6.93145752e-1f), x));
    V p = fused(all(5.082762527590693718096e-04f), r, all(6.757896990527504603057e-03f));
    p = fused(fused(p, r, all(5.114512081637298353406e-02f)), r, all(2.473615434895520810817e-01f));
    p = fused(fused(p, r, all(7.257664613233124478488e-01f)), r, all(9.999999999980870924916e-01f));
    V q = fused(fused(all(2.159509375685829852307e-02f), r, all(-2.742335390411667452936e-01f)), r, all(1));
    return scale(over(p, q), k);
}

/* ---- the net ---- */

enum { W = 24, L = 16, T = 16, C = 10, Y = 1000, INPUT = 10 * W, ROWS = INPUT + 1 + C, TILE = ROWS * L, N = T * TILE + L };
/* A tile holds 240 rows of input weights, one row of biases and 10 rows of output weights, 16 neurons wide.
   After the 16 tiles come the 10 output biases and 6 unused numbers. */

static unsigned quiet(void) { unsigned old = _mm_getcsr(); _mm_setcsr(old | 0x8040); return old; } /* treat 1e-40 as 0, it cannot change a weight */

API int size(void) { return N; }

/* digits: 24 + 1000 of them.
   h [16][1000][16]   what the neurons put out
   on [16][1000]      which of the 16 fired, one bit each
   z [1001][10]       the outputs before the softmax, one row for every input on which something fired and a last one for all the others
   slot [1000]        the row that belongs to each input
   fired [256]        on how many inputs each neuron fired, added to what is there
   Returns the number of inputs on which something fired. */
API int forward(const float *P, const uint8_t *digits, float *h, uint16_t *on, float *z, int32_t *slot, int32_t *fired) {
    unsigned old = quiet();
    static float out[Y][L] ALIGNED;
    static uint16_t any[Y];
    memset(out, 0, sizeof out);
    memset(any, 0, sizeof any);
    for (int t = 0; t < T; t++) {
        const float *p = P + t * TILE;
        float to_out[L][L] ALIGNED = {{0}};
        V bias = load(p + INPUT * L);
        I count = loadi(fired + t * L);
        for (int c = 0; c < C; c++) for (int j = 0; j < L; j++) to_out[j][c] = p[(INPUT + 1 + c) * L + j];
        for (int e = 0; e < Y; e += 8) {
            const uint8_t *x = digits + e;
            float *he = h + (t * Y + e) * L;
            unsigned some = 0;
            V a[8];
            for (int q = 0; q < 8; q++) a[q] = load(p + x[q] * L);
            for (int i = 1; i < W; i++) for (int q = 0; q < 8; q++) a[q] = add(a[q], load(p + (10 * i + x[i + q]) * L));
            for (int q = 0; q < 8; q++) {
                V v = add(a[q], bias);
                unsigned m = fires(v);
                store(he + q * L, where(v, v));
                on[t * Y + e + q] = m;
                any[e + q] |= m;
                some |= m;
                count = tally(count, v);
            }
            if (!some) continue;
            for (int q = 0; q < 8; q++) a[q] = load(out[e + q]);
            for (; some; some &= some - 1) {
                int j = __builtin_ctz(some);
                V w = load(to_out[j]);
                for (int q = 0; q < 8; q++) a[q] = fused(all(he[q * L + j]), w, a[q]);
            }
            for (int q = 0; q < 8; q++) store(out[e + q], a[q]);
        }
        storei(fired + t * L, count);
    }
    int n = 0;
    float row[L] ALIGNED;
    V bias = load(P + T * TILE);
    for (int e = 0; e < Y; e++) {
        slot[e] = any[e] ? n : -1;
        if (!any[e]) continue;
        store(row, add(load(out[e]), bias));
        memcpy(z + C * n++, row, C * sizeof *z);
    }
    memcpy(z + C * n, P + T * TILE, C * sizeof *z);
    for (int e = 0; e < Y; e++) if (slot[e] < 0) slot[e] = n;
    _mm_setcsr(old);
    return n;
}

/* Turns rows of z into probabilities. */
API void softmax(float *z, int rows) {
    float e[L] ALIGNED = {0};
    for (int i = 0; i < rows; i++, z += C) {
        float top = z[0];
        for (int c = 1; c < C; c++) if (z[c] > top) top = z[c];
        for (int c = 0; c < C; c++) e[c] = z[c] - top;
        V x = power(load(e));
        store(e, x);
        float sum = ((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]));
        sum += e[8];
        sum += e[9];
        store(e, over(x, all(sum)));
        memcpy(z, e, C * sizeof *z);
    }
}

/* One row of Adam. */
INLINE void adam(float *p, float *m0, float *v0, V g, V rate) {
    V m = load(m0), v = load(v0);
    v = add(v, mul(all(.001f), sub(mul(g, g), v)));
    store(v0, v);
    if (none(m, g)) return; /* no gradient and no momentum: the weights stay */
    m = add(m, mul(all(.1f), sub(g, m)));
    store(m0, m);
    store(p, sub(load(p), over(mul(rate, m), add(root(v), all(1e-8f)))));
}

/* One Adam step. pr: the rows of z after the softmax. rate: the step size with Adam's correction already in it.
   cut: where the matrix library splits the thousand inputs (448, 288 and 264 with AVX-512). Returns how many of the 1000 guesses were right. */
API int learn(float *P, float *M, float *S, const uint8_t *digits, const float *h, const uint16_t *on, const float *pr, const int32_t *slot, float rate, const int32_t *cut) {
    unsigned old = quiet();
    static float error[Y][L] ALIGNED, g[TILE] ALIGNED, part[TILE] ALIGNED;
    V k = all(rate), sum = all(0);
    int right = 0;
    for (int e = 0, row = -1, best = 0; e < Y; e++) {
        const float *q = pr + slot[e] * C;
        int answer = digits[e + W];
        if (slot[e] != row) { row = slot[e]; best = 0; for (int c = 1; c < C; c++) if (q[c] > q[best]) best = c; }
        right += best == answer;
        memcpy(error[e], q, C * sizeof *q);
        error[e][answer] -= 1;
        V v = over(load(error[e]), all(1000));
        sum = add(sum, v);
        store(error[e], v);
    }
    for (int t = 0; t < T; t++) {
        float *p = P + t * TILE, *m = M + t * TILE, *s = S + t * TILE;
        const uint16_t *o = on + t * Y;
        V bias = all(0), w[C];
        unsigned some = 0;
        for (int e = 0; e < Y; e++) some |= o[e];
        if (!some) {
            for (int r = 0; r < ROWS; r++) adam(p + r * L, m + r * L, s + r * L, all(0), k);
            continue;
        }
        for (int c = 0; c < C; c++) w[c] = load(p + (INPUT + 1 + c) * L);
        memset(g, 0, sizeof g);
        for (int e = 0, block = 0; e < Y; block++) {
            float *to = block ? part : g;
            V a[C];
            for (int c = 0; c < C; c++) a[c] = all(0);
            if (block) memset(part, 0, sizeof part);
            for (int end = e + cut[block]; e < end; e++) {
                if (!o[e]) continue;
                const uint8_t *x = digits + e;
                V he = load(h + (t * Y + e) * L), d = all(0);
                for (int c = 0; c < C; c++) d = fused(all(error[e][c]), w[c], d);
                d = where(he, d); /* a neuron that didn't fire gets no correction */
                bias = add(bias, d);
                for (int i = 0; i < W; i++) { float *r = to + (10 * i + x[i]) * L; store(r, add(load(r), d)); }
                for (int c = 0; c < C; c++) a[c] = fused(all(error[e][c]), he, a[c]);
            }
            for (int c = 0; c < C; c++) store(to + (INPUT + 1 + c) * L, a[c]);
            if (block) for (int r = 0; r < ROWS; r++) store(g + r * L, add(load(g + r * L), load(part + r * L)));
        }
        store(g + INPUT * L, bias);
        for (int r = 0; r < ROWS; r++) adam(p + r * L, m + r * L, s + r * L, load(g + r * L), k);
    }
    adam(P + T * TILE, M + T * TILE, S + T * TILE, sum, k);
    _mm_setcsr(old);
    return right;
}
