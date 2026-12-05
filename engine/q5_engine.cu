// Spillway dense engine, step 1: a correct forward pass for the qwen35 dense family (Qwen3.8 27B) at any width.
// One token at a time, one kernel per operation, no fusion and no graphs yet: this version exists to be checked
// layer by layer against tools/q5_ref.py. Speed work comes after it matches.
// Weights: Q4_K (repacked to 152 byte blocks at load), Q6_K (as stored), F32.
// usage: q5_engine MANIFEST --ids a,b,c [--gen N] [--dump FILE] [--device D]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
static const int T_F32 = 0, T_Q4K = 12, T_Q6K = 14, B4 = 152, B6 = 210;

struct Ten { std::string kind; int type = -1, rows = 0, cols = 0; size_t off = 0, nbytes = 0; uint8_t* d = nullptr; const float* f() const { return (const float*)d; } };
static std::map<std::string, Ten> TT;
static std::map<std::string, double> KV;

static float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) { if (!m) u = s << 31; else { e = 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; u = (s << 31) | ((e + 112) << 23) | (m << 13); } }
    else if (e == 31) u = (s << 31) | 0x7F800000 | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}
static void scale_min(int j, const uint8_t* q, uint8_t* sc, uint8_t* mn) {
    if (j < 4) { *sc = q[j] & 63; *mn = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static cudaStream_t g_st = 0;
__device__ inline float sigm(float x) { return 1.f / (1.f + expf(-x)); }

// ---------------------------------------------------------------- weight kernels (one token)
__global__ void k_q4k(const uint8_t* __restrict__ W, const float* __restrict__ x, const float* __restrict__ sx, float* y, int R, int NB) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= R) return;
    const uint8_t* rp = W + (size_t)row * NB * B4;
    const int k = lane >> 3, i0 = (lane & 7) * 4;
    float acc = 0.f, mac = 0.f;
    for (int b = 0; b < NB; b++) {
        const uint8_t* bp = rp + (size_t)b * B4;
        const uint32_t w = *(const uint32_t*)(bp + lane * 4);
        const float d = *(const float*)(bp + 144);
        const float s0 = d * bp[128 + 2 * k], s1 = d * bp[129 + 2 * k];
        const float* xt = x + b * 256 + k * 64 + i0;
        for (int j = 0; j < 4; j++) { const uint32_t q = (w >> (8 * j)) & 255; acc += s0 * (q & 15) * xt[j] + s1 * (q >> 4) * xt[32 + j]; }
        if (lane < 8) mac += *(const float*)(bp + 148) * bp[136 + lane] * sx[b * 8 + lane];
    }
    float v = acc - mac;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0) y[row] = v;
}
__global__ void k_q6k(const uint8_t* __restrict__ W, const float* __restrict__ x, const float* __restrict__ sx16, float* y, int R, int NB) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, is = lane >> 4;
    if (row >= R) return;
    float acc = 0.f;
    for (int b = 0; b < NB; b++) {
        const uint8_t* bp = W + ((size_t)row * NB + b) * B6;
        const float d = __half2float(*(const __half*)(bp + 208));
        const int8_t* sc = (const int8_t*)(bp + 192);
        const float* xt = x + b * 256 + lane;
        for (int hf = 0; hf < 2; hf++) {
            const uint32_t a = bp[hf * 64 + lane], c = bp[hf * 64 + 32 + lane], h = bp[128 + hf * 32 + lane];
            const int8_t* s = sc + hf * 8 + is;
            acc += d * (s[0] * (float)((a & 15) | ((h & 3) << 4)) * xt[hf * 128]
                      + s[2] * (float)((c & 15) | (((h >> 2) & 3) << 4)) * xt[hf * 128 + 32]
                      + s[4] * (float)((a >> 4) | (((h >> 4) & 3) << 4)) * xt[hf * 128 + 64]
                      + s[6] * (float)((c >> 4) | (((h >> 6) & 3) << 4)) * xt[hf * 128 + 96]);
        }
        if (lane < 16) acc -= 32.f * d * sc[lane] * sx16[b * 16 + lane];
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) y[row] = acc;
}
__global__ void k_sums(const float* x, int n, float* s32, float* s16) {       // sums of 16 and of 32 consecutive inputs
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 32 >= n) return;
    float a = 0, b = 0;
    for (int l = 0; l < 16; l++) { a += x[i * 32 + l]; b += x[i * 32 + 16 + l]; }
    s16[2 * i] = a; s16[2 * i + 1] = b; s32[i] = a + b;
}
__global__ void k_embed_q4k(const uint8_t* W, const int* ctl, int NB, float* x) {    // one row of a repacked Q4_K matrix
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NB * 256) return;
    const int tok = ctl[0];
    const int b = i >> 8, r = i & 255, sub = r >> 5, l = r & 31;
    const uint8_t* bp = W + ((size_t)tok * NB + b) * B4;
    const uint8_t q = bp[(sub >> 1) * 32 + l];
    x[i] = *(const float*)(bp + 144) * bp[128 + sub] * (float)((sub & 1) ? (q >> 4) : (q & 15)) - *(const float*)(bp + 148) * bp[136 + sub];
}

// ---------------------------------------------------------------- small kernels
__global__ void k_norm(const float* x, const float* w, float* out, int n, float eps) {     // RMS norm, one block
    __shared__ float red[1024];
    float s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    red[threadIdx.x] = s; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    const float inv = rsqrtf(red[0] / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv * w[i];
}
__global__ void k_add(float* x, const float* y, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] += y[i]; }
__global__ void k_swiglu(const float* g, const float* u, float* h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) h[i] = g[i] * sigm(g[i]) * u[i];
}
// conv over the last 4 inputs (3 kept in hist, newest last) then SiLU; w is [channel][tap]
__global__ void k_conv(const float* cur, float* hist, const float* w, float* c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const float h0 = hist[i], h1 = hist[n + i], h2 = hist[2 * n + i], h3 = cur[i];
    const float v = h0 * w[i * 4] + h1 * w[i * 4 + 1] + h2 * w[i * 4 + 2] + h3 * w[i * 4 + 3];
    c[i] = v * sigm(v);
    hist[i] = h1; hist[n + i] = h2; hist[2 * n + i] = h3;
}
__global__ void k_l2(float* c, int dim, float eps) {                       // one block per head, normalize in place
    __shared__ float red[256];
    float* p = c + (size_t)blockIdx.x * dim;
    const float v = threadIdx.x < dim ? p[threadIdx.x] : 0.f;
    red[threadIdx.x] = v * v; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    if (threadIdx.x < dim) p[threadIdx.x] = v * rsqrtf(red[0] + eps);
}
// gated delta net: one block per value head, thread j owns row j of that head's state
__global__ void k_gdn(float* S, const float* c, const float* araw, const float* braw, const float* dtb, const float* A,
                      float* o, int NKH, int SD) {
    const int h = blockIdx.x, j = threadIdx.x;
    const float* q = c + (size_t)(h % NKH) * SD; const float* k = c + (size_t)(NKH + h % NKH) * SD;
    const float v = c[(size_t)(2 * NKH + h) * SD + j];
    const float al = araw[h] + dtb[h], sp = al > 20.f ? al : log1pf(expf(al));
    const float eg = expf(sp * A[h]), beta = sigm(braw[h]), qs = rsqrtf((float)SD);
    float* row = S + ((size_t)h * SD + j) * SD;
    float sk = 0;
    for (int i = 0; i < SD; i++) sk += row[i] * k[i];
    const float d = (v - eg * sk) * beta;
    float out = 0;
    for (int i = 0; i < SD; i++) { const float s = row[i] * eg + d * k[i]; row[i] = s; out += s * q[i] * qs; }
    o[(size_t)h * SD + j] = out;
}
__global__ void k_gate_norm(const float* o, const float* nw, const float* z, float* out, int SD, float eps) {   // per head
    __shared__ float red[256];
    const size_t b = (size_t)blockIdx.x * SD;
    const float v = threadIdx.x < SD ? o[b + threadIdx.x] : 0.f;
    red[threadIdx.x] = v * v; __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) { if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x < SD) { const float zz = z[b + threadIdx.x]; out[b + threadIdx.x] = v * rsqrtf(red[0] / SD + eps) * nw[threadIdx.x] * zz * sigm(zz); }
}
// attention prep: blocks 0..NH-1 are query heads (rows of qf are [query | gate]), blocks NH.. are key heads.
// RMS norm over the head, norm weight, RoPE on the first 64 dims (pairs i, i+32). Keys and values go to the cache.
__global__ void k_qk_prep(const float* qf, const float* kk, const float* vv, const float* qnw, const float* knw, float* qr,
                          float* Kc, float* Vc, int NH, int NKV, int HD, const int* ctl, float base, float eps) {
    __shared__ float red[256], val[256];
    const int pos = ctl[1];
    const int b = blockIdx.x, d = threadIdx.x;
    const bool isq = b < NH;
    const float v = isq ? qf[(size_t)b * 2 * HD + d] : kk[(size_t)(b - NH) * HD + d];
    red[d] = v * v; __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) { if (d < s) red[d] += red[d + s]; __syncthreads(); }
    val[d] = v * rsqrtf(red[0] / HD + eps) * (isq ? qnw[d] : knw[d]); __syncthreads();
    float r = val[d];
    if (d < 64) {
        const int i = d & 31;
        const float th = (float)pos * powf(base, -(float)i / 32.f), cs = cosf(th), sn = sinf(th);
        r = d < 32 ? val[d] * cs - val[d + 32] * sn : val[d - 32] * sn + val[d] * cs;
    }
    if (isq) qr[(size_t)b * HD + d] = r;
    else { const size_t at = ((size_t)pos * NKV + (b - NH)) * HD + d; Kc[at] = r; Vc[at] = vv[(size_t)(b - NH) * HD + d]; }
}
// one block per query head: scores over the n cached positions, softmax, weighted values, sigmoid gate
__global__ void k_attn(const float* qr, const float* qf, const float* Kc, const float* Vc, float* scr, float* out,
                       int NH, int NKV, int HD, const int* ctl, int CTX) {
    __shared__ float red[256];
    const int h = blockIdx.x, g = h / (NH / NKV), d = threadIdx.x, n = ctl[1] + 1;
    const float* q = qr + (size_t)h * HD; float* p = scr + (size_t)h * CTX;
    const float sc = rsqrtf((float)HD);
    float m = -INFINITY;
    for (int t = d; t < n; t += blockDim.x) {
        const float* k = Kc + ((size_t)t * NKV + g) * HD; float s = 0;
        for (int i = 0; i < HD; i++) s += k[i] * q[i];
        p[t] = s * sc; m = fmaxf(m, s * sc);
    }
    red[d] = m; __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) { if (d < s) red[d] = fmaxf(red[d], red[d + s]); __syncthreads(); }
    const float M = red[0]; __syncthreads();
    float sum = 0;
    for (int t = d; t < n; t += blockDim.x) { const float e = expf(p[t] - M); p[t] = e; sum += e; }
    red[d] = sum; __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) { if (d < s) red[d] += red[d + s]; __syncthreads(); }
    const float tot = red[0];
    float acc = 0;
    for (int t = 0; t < n; t++) acc += p[t] * Vc[((size_t)t * NKV + g) * HD + d];
    out[(size_t)h * HD + d] = acc / tot * sigm(qf[(size_t)h * 2 * HD + HD + d]);
}

// greedy pick on the GPU: the next token goes straight back into the control block
__global__ void k_argmax(const float* lg, int V, int* ctl, int* outtok) {
    __shared__ float bv[1024]; __shared__ int bi[1024];
    float m = -INFINITY; int at = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) if (lg[i] > m) { m = lg[i]; at = i; }
    bv[threadIdx.x] = m; bi[threadIdx.x] = at; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) {
        if (threadIdx.x < o) {
            const float a = bv[threadIdx.x + o]; const int ai = bi[threadIdx.x + o];
            if (a > bv[threadIdx.x] || (a == bv[threadIdx.x] && ai < bi[threadIdx.x])) { bv[threadIdx.x] = a; bi[threadIdx.x] = ai; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { outtok[ctl[2]] = bi[0]; ctl[0] = bi[0]; ctl[1] += 1; ctl[2] += 1; }
}

// ---------------------------------------------------------------- engine
static float *g_s32, *g_s16;
static bool g_prof = false;
static std::map<std::string, std::pair<double, double>> g_pt;      // kind -> (ms, bytes)
static void mv(const Ten& W, const float* x, float* y) {                  // y = W x
    CK(cudaGetLastError());
    std::chrono::high_resolution_clock::time_point p0;
    if (g_prof) { cudaDeviceSynchronize(); p0 = std::chrono::high_resolution_clock::now(); }
    k_sums<<<(W.cols / 32 + 255) / 256, 256, 0, g_st>>>(x, W.cols, g_s32, g_s16);
    const int grid = (W.rows + 7) / 8;
    if (W.type == T_Q4K) k_q4k<<<grid, 256, 0, g_st>>>(W.d, x, g_s32, y, W.rows, W.cols / 256);
    else if (W.type == T_Q6K) k_q6k<<<grid, 256, 0, g_st>>>(W.d, x, g_s16, y, W.rows, W.cols / 256);
    else { printf("matrix type %d is not supported yet\n", W.type); exit(1); }
    if (g_prof) { cudaDeviceSynchronize(); auto& e = g_pt[W.kind]; e.first += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - p0).count(); e.second += (double)W.nbytes; }
}
static const Ten& tn(const std::string& n) {
    auto it = TT.find(n);
    if (it == TT.end() || !it->second.d) { printf("tensor %s missing\n", n.c_str()); exit(1); }
    return it->second;
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: q5_engine MANIFEST --ids a,b,c [--gen N] [--dump FILE] [--device D]\n"); return 1; }
    std::vector<int> ids; int gen = 0, device = 0, bench = 0, prof = 0; const char* dump = nullptr;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--ids" && i + 1 < argc) { char* s = argv[++i]; for (char* p = strtok(s, ","); p; p = strtok(nullptr, ",")) ids.push_back(atoi(p)); }
        else if (a == "--gen" && i + 1 < argc) gen = atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--bench" && i + 1 < argc) bench = atoi(argv[++i]);
        else if (a == "--prof" && i + 1 < argc) prof = atoi(argv[++i]);
        else if (a == "--device" && i + 1 < argc) device = atoi(argv[++i]);
    }
    CK(cudaSetDevice(device));
    auto t0 = std::chrono::high_resolution_clock::now();
    // ---- manifest
    FILE* mf = fopen(argv[1], "r"); if (!mf) { printf("cannot open %s\n", argv[1]); return 1; }
    char line[2048], model[1024] = "", name[512]; std::vector<std::string> order;
    while (fgets(line, sizeof line, mf)) {
        if (line[0] == 'M') { strcpy(model, line + 2); model[strcspn(model, "\r\n")] = 0; }
        else if (line[0] == 'K') { double v; if (sscanf(line + 2, "%511s %lf", name, &v) == 2) KV[name] = v; }
        else if (line[0] == 'T') { Ten t; unsigned long long off, nb; if (sscanf(line + 2, "%511s %d %d %d %llu %llu", name, &t.type, &t.rows, &t.cols, &off, &nb) == 6) { t.off = off; t.nbytes = nb; std::string nm = name; const size_t dot = nm.rfind("blk.", 0) == 0 ? nm.find('.', 4) : std::string::npos; t.kind = (dot == std::string::npos ? nm : nm.substr(dot + 1)) + (t.type == T_Q4K ? " Q4_K" : t.type == T_Q6K ? " Q6_K" : ""); TT[name] = t; order.push_back(name); } }
    }
    fclose(mf);
    const int NLALL = (int)KV["block_count"], NL = NLALL - (int)KV["nextn_predict_layers"], E = (int)KV["embedding_length"];
    const int FF = (int)KV["feed_forward_length"], NH = (int)KV["attention.head_count"], NKV = (int)KV["attention.head_count_kv"];
    const int HD = (int)KV["attention.key_length"], SD = (int)KV["ssm.state_size"], NKH = (int)KV["ssm.group_count"];
    const int NVH = (int)KV["ssm.time_step_rank"], EVERY = (int)KV["full_attention_interval"], CTX = 4096;
    const float BASE = (float)KV["rope.freq_base"], EPS = (float)KV["attention.layer_norm_rms_epsilon"];
    const int QKV = (2 * NKH + NVH) * SD, VD = NVH * SD, AD = NH * HD;
    // ---- weights
    FILE* f = fopen(model, "rb"); if (!f) { printf("cannot open %s\n", model); return 1; }
    std::vector<uint8_t> buf, rep; size_t vram = 0;
    for (auto& nm : order) {
        Ten& t = TT[nm];
        if (nm.find(".nextn.") != std::string::npos) continue;               // the draft head comes later
        const int il = nm.rfind("blk.", 0) == 0 ? atoi(nm.c_str() + 4) : -1;
        if (il >= NL) continue;
        buf.resize(t.nbytes);
        _fseeki64(f, (long long)t.off, SEEK_SET);
        if (fread(buf.data(), 1, t.nbytes, f) != t.nbytes) { printf("short read of %s\n", nm.c_str()); return 1; }
        const uint8_t* src = buf.data(); size_t n = t.nbytes;
        if (t.type == T_Q4K) {
            const size_t nb = t.nbytes / 144; rep.resize(nb * B4);
            for (size_t i = 0; i < nb; i++) {
                const uint8_t* s = buf.data() + i * 144; uint8_t* d = rep.data() + i * B4;
                memcpy(d, s + 16, 128);
                for (int j = 0; j < 8; j++) scale_min(j, s + 4, d + 128 + j, d + 136 + j);
                const float dd = h2f(s[0] | (s[1] << 8)), dm = h2f(s[2] | (s[3] << 8));
                memcpy(d + 144, &dd, 4); memcpy(d + 148, &dm, 4);
            }
            src = rep.data(); n = rep.size();
        } else if (t.type != T_Q6K && t.type != T_F32) { printf("%s has type %d, not supported yet (F32, Q4_K, Q6_K are)\n", nm.c_str(), t.type); return 1; }
        CK(cudaMalloc(&t.d, n + 64)); CK(cudaMemcpy(t.d, src, n, cudaMemcpyHostToDevice)); vram += n;
    }
    fclose(f);
    // ---- state and scratch
    auto dev = [&](size_t nfloat) { float* p; CK(cudaMalloc(&p, nfloat * 4)); CK(cudaMemset(p, 0, nfloat * 4)); vram += nfloat * 4; return p; };
    const int BIG = std::max(std::max(FF, QKV), std::max(2 * AD, E));
    float *x = dev(E), *h = dev(E), *y = dev(E), *qkv = dev(QKV), *c = dev(QKV), *z = dev(VD), *ar = dev(NVH), *br = dev(NVH), *o = dev(VD), *og = dev(VD);
    float *qf = dev(2 * AD), *kk = dev(NKV * HD), *vv = dev(NKV * HD), *qr = dev(AD), *att = dev(AD), *scr = dev((size_t)NH * CTX);
    float *fg = dev(FF), *fu = dev(FF), *fh = dev(FF), *logits = dev(TT["output.weight"].rows);
    g_s32 = dev(BIG / 32 + 64); g_s16 = dev(BIG / 16 + 64);
    std::vector<float*> S(NL, nullptr), H(NL, nullptr), Kc(NL, nullptr), Vc(NL, nullptr);
    for (int il = 0; il < NL; il++) {
        if ((il + 1) % EVERY) { S[il] = dev((size_t)NVH * SD * SD); H[il] = dev((size_t)3 * QKV); }
        else { Kc[il] = dev((size_t)CTX * NKV * HD); Vc[il] = dev((size_t)CTX * NKV * HD); }
    }
    printf("loaded in %.1f s: %d layers, width %d, %.2f GiB on the GPU\n", std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count(), NL, E, vram / 1073741824.0);

    const int V = TT["output.weight"].rows;
    int *ctl, *outtok; CK(cudaMalloc(&ctl, 64 * 4)); CK(cudaMemset(ctl, 0, 64 * 4)); CK(cudaMalloc(&outtok, 8192 * 4));
    std::vector<float> hl(V), hx(E), dumpv;
    auto step = [&](int tok, int pos, bool want, bool dmp, bool host) {
        if (host) { const int tp[2] = {tok, pos}; CK(cudaMemcpy(ctl, tp, 8, cudaMemcpyHostToDevice)); }
        const Ten& emb = tn("token_embd.weight");
        if (emb.type != T_Q4K) { printf("token_embd type %d not supported yet\n", emb.type); exit(1); }
        k_embed_q4k<<<(E + 255) / 256, 256, 0, g_st>>>(emb.d, ctl, E / 256, x);
        for (int il = 0; il < NL; il++) {
            const std::string p = "blk." + std::to_string(il) + ".";
            k_norm<<<1, 1024, 0, g_st>>>(x, tn(p + "attn_norm.weight").f(), h, E, EPS);
            if ((il + 1) % EVERY) {                                          // gated delta net
                mv(tn(p + "attn_qkv.weight"), h, qkv); mv(tn(p + "attn_gate.weight"), h, z);
                mv(tn(p + "ssm_alpha.weight"), h, ar); mv(tn(p + "ssm_beta.weight"), h, br);
                k_conv<<<(QKV + 255) / 256, 256, 0, g_st>>>(qkv, H[il], tn(p + "ssm_conv1d.weight").f(), c, QKV);
                k_l2<<<2 * NKH, 128, 0, g_st>>>(c, SD, EPS);
                k_gdn<<<NVH, SD, 0, g_st>>>(S[il], c, ar, br, tn(p + "ssm_dt.bias").f(), tn(p + "ssm_a").f(), o, NKH, SD);
                k_gate_norm<<<NVH, 128, 0, g_st>>>(o, tn(p + "ssm_norm.weight").f(), z, og, SD, EPS);
                mv(tn(p + "ssm_out.weight"), og, y);
            } else {                                                         // full attention
                mv(tn(p + "attn_q.weight"), h, qf); mv(tn(p + "attn_k.weight"), h, kk); mv(tn(p + "attn_v.weight"), h, vv);
                k_qk_prep<<<NH + NKV, 256, 0, g_st>>>(qf, kk, vv, tn(p + "attn_q_norm.weight").f(), tn(p + "attn_k_norm.weight").f(), qr, Kc[il], Vc[il], NH, NKV, HD, ctl, BASE, EPS);
                k_attn<<<NH, 256, 0, g_st>>>(qr, qf, Kc[il], Vc[il], scr, att, NH, NKV, HD, ctl, CTX);
                mv(tn(p + "attn_output.weight"), att, y);
            }
            k_add<<<(E + 255) / 256, 256, 0, g_st>>>(x, y, E);
            if (dmp) { CK(cudaMemcpy(hx.data(), x, E * 4, cudaMemcpyDeviceToHost)); dumpv.insert(dumpv.end(), hx.begin(), hx.end()); }
            k_norm<<<1, 1024, 0, g_st>>>(x, tn(p + "post_attention_norm.weight").f(), h, E, EPS);
            mv(tn(p + "ffn_gate.weight"), h, fg); mv(tn(p + "ffn_up.weight"), h, fu);
            k_swiglu<<<(FF + 255) / 256, 256, 0, g_st>>>(fg, fu, fh, FF);
            mv(tn(p + "ffn_down.weight"), fh, y);
            k_add<<<(E + 255) / 256, 256, 0, g_st>>>(x, y, E);
            if (dmp) { CK(cudaMemcpy(hx.data(), x, E * 4, cudaMemcpyDeviceToHost)); dumpv.insert(dumpv.end(), hx.begin(), hx.end()); }
        }
        if (!want) return;
        k_norm<<<1, 1024, 0, g_st>>>(x, tn("output_norm.weight").f(), h, E, EPS);
        mv(tn("output.weight"), h, logits);
        if (host) CK(cudaMemcpy(hl.data(), logits, (size_t)V * 4, cudaMemcpyDeviceToHost));
        else k_argmax<<<1, 1024, 0, g_st>>>(logits, V, ctl, outtok);
    };
    auto report = [&](int stepno) {
        const float mx = *std::max_element(hl.begin(), hl.end());
        double sum = 0; for (float v : hl) sum += exp((double)v - mx);
        std::vector<int> idx(V); for (int i = 0; i < V; i++) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return hl[a] > hl[b]; });
        printf("step %d:", stepno);
        for (int i = 0; i < 5; i++) printf("  %d %.3f", idx[i], exp((double)hl[idx[i]] - mx) / sum);
        printf("\n"); fflush(stdout);
        return idx[0];
    };
    int pos = 0;
    for (size_t i = 0; i < ids.size(); i++, pos++) {
        const bool last = i + 1 == ids.size();
        step(ids[i], pos, last, last && dump, true);
    }
    CK(cudaDeviceSynchronize());
    if (dump) {
        FILE* d = fopen(dump, "wb");
        fwrite(dumpv.data(), 4, dumpv.size(), d); fwrite(hl.data(), 4, hl.size(), d); fclose(d);
        printf("dump: %zu layer vectors and %d logits -> %s\n", dumpv.size() / E, V, dump);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    for (int g = 0; g < gen; g++) {
        const int nxt = report(g);
        if (g + 1 < gen) step(nxt, pos++, true, false, true);
    }
    if (gen > 1) printf("%.1f ms per generated token (unfused, synchronous checks)\n", std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t1).count() / (gen - 1));
    if (prof > 0) {
        int nxt = (int)(std::max_element(hl.begin(), hl.end()) - hl.begin());
        step(nxt, pos++, true, false, true); CK(cudaDeviceSynchronize());           // warm
        g_prof = true;
        auto q0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < prof; i++) { nxt = (int)(std::max_element(hl.begin(), hl.end()) - hl.begin()); step(nxt, pos++, true, false, true); }
        CK(cudaDeviceSynchronize());
        const double tot = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - q0).count() / prof;
        g_prof = false;
        std::vector<std::pair<double, std::string>> v; double sum = 0, bytes = 0;
        for (auto& e : g_pt) { v.push_back({e.second.first / prof, e.first}); sum += e.second.first / prof; bytes += e.second.second / prof; }
        std::sort(v.rbegin(), v.rend());
        printf("profile, per token (synchronous, so the total is higher than a graph run):\n");
        for (auto& e : v) printf("  %-28s %6.2f ms  %6.2f GB  %5.0f GB/s\n", e.second.c_str(), e.first, g_pt[e.second].second / prof / 1e9, g_pt[e.second].second / prof / 1e9 / (e.first / 1e3));
        printf("  weight matrices together      %6.2f ms  %6.2f GB  %5.0f GB/s\n  everything else              %6.2f ms\n", sum, bytes / 1e9, bytes / 1e9 / (sum / 1e3), tot - sum);
    }
    if (bench > 3) {
        // greedy loop entirely on the GPU: one captured graph per token, the next token never leaves the card
        const int first = (int)(std::max_element(hl.begin(), hl.end()) - hl.begin());
        const int c3[3] = {first, pos, 0}; CK(cudaMemcpy(ctl, c3, 12, cudaMemcpyHostToDevice));
        cudaStream_t st; CK(cudaStreamCreate(&st));
        cudaGraph_t gr; cudaGraphExec_t ge;
        g_st = st;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        step(0, 0, true, false, false);
        CK(cudaStreamEndCapture(st, &gr));
        g_st = 0;
        CK(cudaGraphInstantiate(&ge, gr, 0));
        size_t nodes = 0; cudaGraphGetNodes(gr, nullptr, &nodes);
        for (int i = 0; i < 3; i++) CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        auto b0 = std::chrono::high_resolution_clock::now();
        for (int i = 3; i < bench; i++) CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - b0).count() / (bench - 3);
        std::vector<int> got(bench); CK(cudaMemcpy(got.data(), outtok, (size_t)bench * 4, cudaMemcpyDeviceToHost));
        printf("graph of %zu kernels: %.2f ms per token, %.1f tok/s\nids: %d", nodes, ms, 1000.0 / ms, first);
        for (int i = 0; i < bench && i < 24; i++) printf(" %d", got[i]);
        printf("\n");
    }
    return 0;
}
