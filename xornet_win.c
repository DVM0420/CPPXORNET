/*
 * xornet_win.c - XOR neural network, freestanding (no CRT, no math.h).
 * Only Win32 API (kernel32) is used for output and exit. x64 target.
 *
 * Build (MinGW-w64):
 *   x86_64-w64-mingw32-gcc -O2 -ffreestanding -nostdlib -fno-stack-protector \
 *       xornet_win.c -o xornet_win.exe -lkernel32
 *
 * Build (MSVC, x64 Developer Prompt):
 *   cl /O2 /GS- xornet_win.c /link /NODEFAULTLIB /ENTRY:mainCRTStartup ^
 *       /SUBSYSTEM:CONSOLE kernel32.lib
 */
#include <windows.h>
#include <stdint.h>
#include <stddef.h>

#define BATCH        4
#define INPUT_SIZE   2
#define HIDDEN_SIZE  4
#define OUTPUT_SIZE  1

#define OUT_BUF_SIZE 65536u

static const float data_in[8]  = {0,0, 0,1, 1,0, 1,1};
static const float data_out[4] = {0, 1, 1, 0};

static float lr = 5e-1f;
static uint32_t epochs = 10000;

/* ------------------------------------------------------------------ */
/* Compiler-required helpers (compiler may emit calls to these)        */
/* ------------------------------------------------------------------ */
#if defined(_MSC_VER)
int _fltused = 0;
#pragma function(memset)
#pragma function(memcpy)
#define NOBUILTIN
#else
#define NOBUILTIN __attribute__((used, optimize("no-tree-loop-distribute-patterns")))
#endif

NOBUILTIN void* memset(void* d, int c, size_t n) {
    unsigned char* p = (unsigned char*)d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}

NOBUILTIN void* memcpy(void* d, const void* s, size_t n) {
    unsigned char* p = (unsigned char*)d;
    const unsigned char* q = (const unsigned char*)s;
    while (n--) *p++ = *q++;
    return d;
}

/* ---- math begin ---------------------------------------------------- */
typedef union { float f; uint32_t u; } fbits;

static float m_fabsf(float x) { fbits b; b.f = x; b.u &= 0x7fffffffu; return b.f; }
static float m_fminf(float a, float b) { return a < b ? a : b; }
static float m_fmaxf(float a, float b) { return a > b ? a : b; }

static float m_sqrtf(float x) {
    if (!(x > 0.0f)) return 0.0f;
    fbits b; b.f = x;
    b.u = 0x1fbd1df5u + (b.u >> 1);          /* initial guess */
    float y = b.f;
    for (int i = 0; i < 4; ++i) y = 0.5f * (y + x / y);   /* Newton */
    return y;
}

static float m_expf(float x) {
    if (x > 88.0f)  return 3.0e38f;
    if (x < -87.0f) return 0.0f;
    float t = x * 1.44269504089f;                       /* x / ln2 */
    int32_t n = (int32_t)(t + (t >= 0.0f ? 0.5f : -0.5f));
    float fn = (float)n;
    float r = x - fn * 0.693145751953125f - fn * 1.428606765330187e-06f;
    float p = 1.0f + r*(1.0f + r*(0.5f + r*(1.0f/6.0f + r*(1.0f/24.0f
            + r*(1.0f/120.0f + r*(1.0f/720.0f + r*(1.0f/5040.0f)))))));
    fbits b; b.u = (uint32_t)(n + 127) << 23;           /* 2^n */
    return p * b.f;
}

static float m_logf(float x) {
    if (!(x > 0.0f)) return -3.0e38f;
    fbits b; b.f = x;
    int32_t e = (int32_t)((b.u >> 23) & 0xffu) - 127;
    b.u = (b.u & 0x007fffffu) | 0x3f800000u;            /* mantissa in [1,2) */
    float m = b.f;
    if (m > 1.41421356f) { m *= 0.5f; e += 1; }
    float f  = m - 1.0f;
    float s  = f / (2.0f + f);
    float s2 = s * s;
    float p  = s*(2.0f + s2*(2.0f/3.0f + s2*(0.4f + s2*(2.0f/7.0f + s2*(2.0f/9.0f)))));
    return (float)e * 0.693147180559945f + p;
}

static float m_sinf(float x) {
    const float TWO_PI = 6.28318530717959f;
    const float PI     = 3.14159265358979f;
    const float HALF   = 1.57079632679490f;
    float k = x * (1.0f / TWO_PI);
    int32_t n = (int32_t)(k + (k >= 0.0f ? 0.5f : -0.5f));
    x -= (float)n * TWO_PI;                              /* [-pi, pi] */
    if (x > HALF)       x =  PI - x;
    else if (x < -HALF) x = -PI - x;                     /* [-pi/2, pi/2] */
    float x2 = x * x;
    return x*(1.0f + x2*(-1.0f/6.0f + x2*(1.0f/120.0f + x2*(-1.0f/5040.0f
         + x2*(1.0f/362880.0f + x2*(-1.0f/39916800.0f + x2*(1.0f/6227020800.0f)))))));
}

static float m_cosf(float x) { return m_sinf(x + 1.57079632679490f); }

static float m_tanhf(float x) {
    float a = m_fabsf(x);
    if (a < 0.3f) {
        float x2 = x * x;
        return x*(1.0f + x2*(-1.0f/3.0f + x2*(2.0f/15.0f + x2*(-17.0f/315.0f
             + x2*(62.0f/2835.0f)))));
    }
    float r;
    if (a > 9.0f) r = 1.0f;
    else { float e = m_expf(-2.0f * a); r = (1.0f - e) / (1.0f + e); }
    return x < 0.0f ? -r : r;
}
/* ---- math end ------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* Output via Win32 WriteFile (buffered)                               */
/* ------------------------------------------------------------------ */
static HANDLE   g_out;
static char*    g_buf;
static uint32_t g_len;

static void out_flush(void) {
    DWORD w;
    if (g_len) WriteFile(g_out, g_buf, g_len, &w, NULL);
    g_len = 0;
}

static void out_char(char c) {
    if (g_len >= sizeof g_buf) out_flush();
    g_buf[g_len++] = c;
}

static void out_str(const char* s) { while (*s) out_char(*s++); }

static void out_uint(uint32_t v) {
    char t[10]; int n = 0;
    do { t[n++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (n) out_char(t[--n]);
}

static int fmt_float(char* b, float v, int dec) {
    int n = 0;
    if (v != v) { b[0]='n'; b[1]='a'; b[2]='n'; return 3; }
    if (v < 0.0f) { b[n++] = '-'; v = -v; }
    if (v > 4.0e9f) { b[n++]='i'; b[n++]='n'; b[n++]='f'; return n; }

    uint32_t sc = 1;
    for (int i = 0; i < dec; ++i) sc *= 10;

    uint32_t ip = (uint32_t)v;
    uint32_t fr = (uint32_t)(((double)v - (double)ip) * (double)sc + 0.5);
    if (fr >= sc) { ip += 1; fr -= sc; }

    char t[12]; int k = 0;
    do { t[k++] = (char)('0' + ip % 10); ip /= 10; } while (ip);
    while (k) b[n++] = t[--k];

    if (dec > 0) {
        b[n++] = '.';
        for (int i = dec - 1; i >= 0; --i) {
            uint32_t d = fr;
            for (int j = 0; j < i; ++j) d /= 10;
            b[n++] = (char)('0' + d % 10);
        }
    }
    return n;
}

static void out_float(float v, int dec, int width) {
    char t[48];
    int n = fmt_float(t, v, dec);
    for (int i = n; i < width; ++i) out_char(' ');
    for (int i = 0; i < n; ++i) out_char(t[i]);
}

/* ------------------------------------------------------------------ */
/* Neural network                                                      */
/* ------------------------------------------------------------------ */
static int print_matrix(const float* mat, uint64_t x, uint64_t y) {
    if (x == 0 || y == 0 || mat == NULL) {
        out_str("Ma tran rong hoac khong hop le!\n");
        return 1;
    }
    for (uint64_t i = 0; i < x; ++i) {
        for (uint64_t j = 0; j < y; ++j) {
            out_float(mat[i * y + j], 2, 8);
            out_char(' ');
        }
        out_char('\n');
    }
    return 0;
}

static void transpose(const float* src, float* dst, size_t rows, size_t cols) {
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            dst[j * rows + i] = src[i * cols + j];
}

static void matmul(const float* a, const float* b, float* c,
                   uint64_t M, uint64_t N, uint64_t K) {
    for (uint64_t idx = 0; idx < M * N; ++idx) c[idx] = 0;
    for (uint64_t i = 0; i < M; ++i) {
        for (uint64_t k = 0; k < K; ++k) {
            float mul = a[i * K + k];
            for (uint64_t j = 0; j < N; ++j) c[i * N + j] += mul * b[k * N + j];
        }
    }
}

static void add_bias(const float* a, const float* bias, float* out,
                     uint64_t x, uint64_t y) {
    for (uint64_t i = 0; i < x; ++i)
        for (uint64_t j = 0; j < y; ++j)
            out[i * y + j] = a[i * y + j] + bias[j];
}

static void tanh_vec(const float* x, float* out, uint32_t size) {
    for (uint32_t i = 0; i < size; ++i) out[i] = m_tanhf(x[i]);
}

static float sigmoidf(float x) { return 1.0f / (1.0f + m_expf(-x)); }

static void sigmoid_vec(const float* x, float* out, uint32_t size) {
    for (uint32_t i = 0; i < size; ++i) out[i] = sigmoidf(x[i]);
}

static void softsignf(const float* x, float* out, uint32_t size) {
    for (uint32_t i = 0; i < size; ++i) out[i] = x[i] / (1.0f + m_fabsf(x[i]));
}

static void rng_gaussian(float* x, uint32_t size, uint32_t seed) {
    uint32_t state = seed;
    const uint32_t a = 1664525u;
    const uint32_t c = 1013904223u;
    const float scale = 1.0f / 4294967296.0f;

    for (uint32_t i = 0; i < size; i += 2) {
        state = a * state + c;
        float u1 = (float)state * scale;
        while (u1 == 0.0f) {
            state = a * state + c;
            u1 = (float)state * scale;
        }
        state = a * state + c;
        float u2 = (float)state * scale;

        float r = m_sqrtf(-2.0f * m_logf(u1));
        float theta = 6.283185307179586f * u2;

        x[i] = r * m_cosf(theta);
        if (i + 1 < size) x[i + 1] = r * m_sinf(theta);
    }
}

static void forward(const float* in, const float* w1, const float* b1,
                    float* h, const float* w2, const float* b2, float* out) {
    float z1[BATCH * HIDDEN_SIZE];
    float z2[BATCH * OUTPUT_SIZE];

    matmul(in, w1, z1, BATCH, HIDDEN_SIZE, INPUT_SIZE);
    add_bias(z1, b1, z1, BATCH, HIDDEN_SIZE);
    tanh_vec(z1, h, BATCH * HIDDEN_SIZE);

    matmul(h, w2, z2, BATCH, OUTPUT_SIZE, HIDDEN_SIZE);
    add_bias(z2, b2, z2, BATCH, OUTPUT_SIZE);
    sigmoid_vec(z2, out, BATCH * OUTPUT_SIZE);
}

static void backward(const float* out, const float* labels, const float* h,
                     const float* w2, const float* in,
                     float* dw2, float* db2, float* dw1, float* db1) {
    float dz2[BATCH * OUTPUT_SIZE];
    float ht[HIDDEN_SIZE * BATCH];
    float w2t[OUTPUT_SIZE * HIDDEN_SIZE];
    float dh[BATCH * HIDDEN_SIZE];
    float xt[INPUT_SIZE * BATCH];
    float dz1[BATCH * HIDDEN_SIZE];

    for (uint64_t i = 0; i < BATCH * OUTPUT_SIZE; ++i)
        dz2[i] = (out[i] - labels[i]) / (float)BATCH;

    transpose(h, ht, BATCH, HIDDEN_SIZE);
    matmul(ht, dz2, dw2, HIDDEN_SIZE, OUTPUT_SIZE, BATCH);
    for (uint64_t i = 0; i < OUTPUT_SIZE; ++i) {
        float s = 0.0f;
        for (uint64_t n = 0; n < BATCH; ++n) s += dz2[n * OUTPUT_SIZE + i];
        db2[i] = s;
    }

    transpose(w2, w2t, HIDDEN_SIZE, OUTPUT_SIZE);
    matmul(dz2, w2t, dh, BATCH, HIDDEN_SIZE, OUTPUT_SIZE);

    for (uint64_t i = 0; i < BATCH * HIDDEN_SIZE; ++i)
        dz1[i] = dh[i] * (1.0f - h[i] * h[i]);           /* tanh derivative */

    transpose(in, xt, BATCH, INPUT_SIZE);
    matmul(xt, dz1, dw1, INPUT_SIZE, HIDDEN_SIZE, BATCH);

    for (uint64_t i = 0; i < HIDDEN_SIZE; ++i) {
        float s = 0.0f;
        for (uint64_t n = 0; n < BATCH; ++n) s += dz1[n * HIDDEN_SIZE + i];
        db1[i] = s;
    }
}

static void update(float* w1, const float* dw1, float* b1, const float* db1,
                   float* w2, const float* dw2, float* b2, const float* db2, float lr_) {
    for (uint64_t i = 0; i < INPUT_SIZE * HIDDEN_SIZE; ++i)  w1[i] -= lr_ * dw1[i];
    for (uint64_t i = 0; i < HIDDEN_SIZE; ++i)               b1[i] -= lr_ * db1[i];
    for (uint64_t i = 0; i < HIDDEN_SIZE * OUTPUT_SIZE; ++i) w2[i] -= lr_ * dw2[i];
    for (uint64_t i = 0; i < OUTPUT_SIZE; ++i)               b2[i] -= lr_ * db2[i];
}

static float bce_loss(const float* model_output, const float* labels, uint64_t batch_size) {
    float loss = 0;
    for (uint64_t i = 0; i < batch_size; ++i) {
        float p = m_fminf(m_fmaxf(model_output[i], 1e-7f), 1.0f - 1e-7f);
        loss -= labels[i] * m_logf(p) + (1.0f - labels[i]) * m_logf(1.0f - p);
    }
    return loss / (float)batch_size;
}

static int app_main(void) {
    g_buf = (char*)VirtualAlloc(
        NULL,
        OUT_BUF_SIZE,
        MEM_COMMIT | MEM_RESERVE,
        PAGE_READWRITE
    );

    float w1[INPUT_SIZE * HIDDEN_SIZE], b1[HIDDEN_SIZE];
    float w2[HIDDEN_SIZE * OUTPUT_SIZE], b2[OUTPUT_SIZE];
    float h[BATCH * HIDDEN_SIZE], out[BATCH * OUTPUT_SIZE];
    float dw1[INPUT_SIZE * HIDDEN_SIZE], db1[HIDDEN_SIZE];
    float dw2[HIDDEN_SIZE * OUTPUT_SIZE], db2[OUTPUT_SIZE];
    float current_loss, lowest_loss;

    g_out = GetStdHandle(STD_OUTPUT_HANDLE);

    /* INITIAL DATA */
    rng_gaussian(w1, INPUT_SIZE * HIDDEN_SIZE, 42);
    rng_gaussian(w2, HIDDEN_SIZE * OUTPUT_SIZE, 1337);
    for (int i = 0; i < HIDDEN_SIZE; ++i) b1[i] = 0;
    for (int i = 0; i < OUTPUT_SIZE; ++i) b2[i] = 0;

    forward(data_in, w1, b1, h, w2, b2, out);
    current_loss = bce_loss(out, data_out, BATCH);
    lowest_loss = current_loss;
    print_matrix(out, BATCH, OUTPUT_SIZE);

    for (uint32_t i = 0; i < epochs; ++i) {
        forward(data_in, w1, b1, h, w2, b2, out);

        current_loss = bce_loss(out, data_out, BATCH);
        out_str("\nLoss : ");
        out_float(current_loss, 6, 0);

        if (current_loss < lowest_loss) lowest_loss = current_loss;

        backward(out, data_out, h, w2, data_in, dw2, db2, dw1, db1);
        update(w1, dw1, b1, db1, w2, dw2, b2, db2, lr);
    }

    out_str("\n\nW1:\n"); print_matrix(w1, INPUT_SIZE, HIDDEN_SIZE);
    out_str("\nb1:\n");   print_matrix(b1, 1, HIDDEN_SIZE);
    out_str("\nW2:\n");   print_matrix(w2, HIDDEN_SIZE, OUTPUT_SIZE);
    out_str("\nb2:\n");   print_matrix(b2, 1, OUTPUT_SIZE);

    forward(data_in, w1, b1, h, w2, b2, out);

    out_str("\nPredictions:\n");
    for (int i = 0; i < 4; ++i) {
        out_uint((uint32_t)data_in[i * 2]);
        out_str(" XOR ");
        out_uint((uint32_t)data_in[i * 2 + 1]);
        out_str(" = ");
        out_uint(out[i] > 0.5f ? 1u : 0u);
        out_char('\n');
    }

    uint32_t correct = 0;
    for (int i = 0; i < 4; ++i)
        if ((out[i] > 0.5f ? 1.0f : 0.0f) == data_out[i]) ++correct;

    out_str("\nCORRECTION : ");
    out_uint(correct);
    out_str("/4");
    out_str("\n\nXORNET END.\n");
    out_flush();
    return 0;
}

void mainCRTStartup(void) {
    ExitProcess((UINT)app_main());
}
