// ================================================================== burst decode
// Several tokens through the batched path in one pass, with the output head and the model's pick at every position.
// It verifies drafted tokens: at each position the model's own pick (same sampler, same settings) is compared with the
// draft. Everything up to the first disagreement is what token-by-token generation produces, because each pick is
// drawn from the model's real distribution for that position.
//
// The pass does not touch the live recurrent state: the new state goes to a side buffer and the scan inputs of every
// token are kept, so any prefix of the burst can be committed exactly afterwards (all of it: copy the side buffer;
// part of it: replay the cheap state scan for just those tokens). Nothing is ever run through the model twice.
static const int BURST_MAX = 64;
struct Burst {
    bool ready = false;
    float* L = nullptr; float* tv = nullptr; int* ti = nullptr;
    float* h_tv = nullptr; int* h_ti = nullptr;
    int nrec = 0;
    cudaGraphExec_t g[BURST_MAX + 1][2] = {};   // one replayable graph per (burst size, greedy)
};
// per position: argmax of n logits (ties -> lowest index, like the top-k sort). One block per position.
__global__ void __launch_bounds__(1024) k_argmax(const float* L, int n, float* outv, int* outi) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const float* l = L + (size_t)blockIdx.x * n;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = l[i]; if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; } }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 32; ++w) if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        outv[blockIdx.x * TOPK] = bv; outi[blockIdx.x * TOPK] = bi;
    }
}
static bool burst_alloc(Engine& e) {
    if (!e.bu) e.bu = new Burst();
    Burst& b = *e.bu;
    if (b.ready) return true;
    if (!e.pf) e.pf = new PF();
    PF& p = *e.pf;
    if (!pf_alloc(p)) return false;
    for (auto& l : e.L) b.nrec += l.recr;
    const size_t R = (size_t)b.nrec * BURST_MAX;
    CKB(cudaMalloc(&b.L, (size_t)BURST_MAX * e.n_vocab * 4));
    CKB(cudaMalloc(&b.tv, BURST_MAX * TOPK * 4)); CKB(cudaMalloc(&b.ti, BURST_MAX * TOPK * 4));
    CKB(cudaMalloc(&p.bQKV, R * 8192 * 4)); CKB(cudaMalloc(&p.bCQ, R * 8192 * 4));
    CKB(cudaMalloc(&p.bQN, R * 2048 * 4)); CKB(cudaMalloc(&p.bKN, R * 2048 * 4)); CKB(cudaMalloc(&p.bGB, R * 64 * 4));
    CKB(cudaMalloc(&p.bS, (size_t)b.nrec * 32 * 128 * 128 * 4)); CKB(cudaMalloc(&p.bcs, (size_t)b.nrec * 8192 * 3 * 4));
    p.bmax = BURST_MAX;
    CKB(cudaMalloc(&p.bHn, (size_t)BURST_MAX * 2048 * 4));
    CKB(cudaMallocHost(&b.h_tv, BURST_MAX * TOPK * 4)); CKB(cudaMallocHost(&b.h_ti, BURST_MAX * TOPK * 4));
    b.ready = true;
    return true;
}
// Tokens toks[hpos .. hpos+n) (already uploaded) through every layer; the model's candidates for the token after each
// of positions i0 .. n-1 land in bu->h_tv / h_ti (row r = position i0 + r; greedy: only entry 0 of each row).
// The live state is unchanged: follow with burst_commit.
static int burst_forward(Engine& e, int n, int i0, bool greedy) {
    Burst& b = *e.bu; PF& p = *e.pf; cudaStream_t s = e.s;
    int m = n - i0;
    cudaGraphExec_t* ge = (i0 == 0 && !getenv("SPW_NOBURSTGRAPH")) ? &b.g[n][greedy ? 1 : 0] : nullptr;
    if (ge && *ge) CKI(cudaGraphLaunch(*ge, s));
    else {
    if (ge) CKI(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    p.bm = true;
    pf_chunk(e, p, e.hpos, n);
    p.bm = false;
    k_pf_norm<<<m, 256, 0, s>>>(p.X + (size_t)i0 * 2048, e.out_norm, nullptr, p.XH, nullptr, e.eps);
    g_bt_force = m <= 32 ? 32 : 64;
    gemm(s, e.head, e.t_head, 8, e.n_vocab, p.XH, m, b.L, e.n_vocab);
    g_bt_force = 0;
    if (greedy) k_argmax<<<m, 1024, 0, s>>>(b.L, e.n_vocab, b.tv, b.ti);
    else {
        int b1 = (e.n_vocab + 2047) / 2048, n2 = b1 * TOPK, b2 = (n2 + 2047) / 2048, n3 = b2 * TOPK;
        for (int i = 0; i < m; ++i) {
            k_topk_stage<<<b1, 1024, 0, s>>>(b.L + (size_t)i * e.n_vocab, nullptr, e.n_vocab, 2048, e.tv1, e.ti1);
            k_topk_stage<<<b2, 1024, 0, s>>>(e.tv1, e.ti1, n2, 2048, e.tv2, e.ti2);
            k_topk_stage<<<1, 1024, 0, s>>>(e.tv2, e.ti2, n3, 2048, b.tv + i * TOPK, b.ti + i * TOPK);
        }
    }
    if (ge) {
        cudaGraph_t gr;
        CKI(cudaStreamEndCapture(s, &gr));
        CKI(cudaGraphInstantiate(ge, gr, 0));
        cudaGraphDestroy(gr);
        CKI(cudaGraphLaunch(*ge, s));
    }
    }
    CKI(cudaMemcpyAsync(b.h_tv, b.tv, (size_t)m * TOPK * 4, cudaMemcpyDeviceToHost, s));
    CKI(cudaMemcpyAsync(b.h_ti, b.ti, (size_t)m * TOPK * 4, cudaMemcpyDeviceToHost, s));
    CKI(cudaStreamSynchronize(s));
    CKI(cudaGetLastError());
    return 0;
}
// After burst_forward(n): make the first `keep` tokens (0 .. n) part of the live state and advance hpos by keep.
static int burst_commit(Engine& e, int n, int keep) {
    PF& p = *e.pf; cudaStream_t s = e.s;
    if (keep > 0) {
        int ri = 0;
        for (auto& l : e.L) if (l.recr) {
            size_t o = (size_t)ri * p.bmax;
            if (keep == n) {
                CKI(cudaMemcpyAsync(l.conv_s, p.bcs + (size_t)ri * 8192 * 3, 8192ull * 3 * 4, cudaMemcpyDeviceToDevice, s));
                CKI(cudaMemcpyAsync(l.S, p.bS + (size_t)ri * 32 * 128 * 128, 32ull * 128 * 128 * 4, cudaMemcpyDeviceToDevice, s));
            } else {
                k_pf_conv_state<<<8192 / 256, 256, 0, s>>>(p.bQKV + o * 8192, keep, l.conv_s, l.conv_s);
                k_pf_gdn_scan<<<128, 256, 0, s>>>(l.S, p.bQN + o * 2048, p.bKN + o * 2048, p.bCQ + o * 8192, p.bGB + o * 64, p.O, keep, l.S);
            }
            ++ri;
        }
    }
    if (keep > 0 && e.has_mtp && e.mtp_on)       // pending h for the MTP block = final hidden state of the last kept token
        CKI(cudaMemcpyAsync(e.mh, p.bHn + (size_t)(keep - 1) * 2048, 2048 * 4, cudaMemcpyDeviceToDevice, s));
    e.h_pos[0] = e.hpos + keep;
    CKI(cudaMemcpyAsync(e.pos, e.h_pos, 4, cudaMemcpyHostToDevice, s));
    CKI(cudaStreamSynchronize(s));
    CKI(cudaGetLastError());
    e.hpos += keep;
    return 0;
}

// ---------------------------------------------------------------- copy drafter
// Finds the longest earlier occurrence of the text we are in the middle of writing (history + the pending token) and
// proposes what followed it. Free: no model, no VRAM. Strong whenever the model repeats text that is already in the
// context: editing code, quoting a document, filling a template, calling a tool with arguments it just read.
static int find_draft(const std::vector<int>& h, int next, int minm, int maxk, int* d, int* mlen) {
    int N = (int)h.size(), best = 0, bp = -1;
    for (int p = N - 2; p >= minm - 1; --p) {
        if (h[p] != next) continue;
        int m = 1;
        while (m < 48 && p - m >= 0 && h[p - m] == h[N - m]) ++m;
        if (m > best) { best = m; bp = p; if (m >= 48) break; }
    }
    *mlen = best;
    if (best < minm) return 0;
    int k = 0;
    for (int q = bp + 1; q < N && k < maxk; ++q) d[k++] = h[q];
    return k;
}

// ---------------------------------------------------------------- draft store
// Text the model wrote before tends to come back: the same tool call, the same boilerplate, the same answer shape.
// The store is one long token array (runs separated by -1). A table maps the hash of every 4-gram to its two most
// recent positions, so a lookup costs two probes however large the store is.
static const uint32_t STORE_SLOTS = 1u << 22;
static const size_t STORE_MAX = 8u << 20;                  // tokens kept in memory; the oldest half is dropped beyond
static inline uint32_t store_hash(int a, int b, int c, int d) {
    uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ull;
    h = (h ^ (uint32_t)b) * 0xC2B2AE3D27D4EB4Full;
    h = (h ^ (uint32_t)c) * 0x165667B19E3779F9ull;
    h = (h ^ (uint32_t)d) * 0x9E3779B97F4A7C15ull;
    return (uint32_t)(h >> 42) & (STORE_SLOTS - 1);
}
static void store_index(Engine& e, size_t from) {
    if (e.sidx.empty()) e.sidx.assign((size_t)STORE_SLOTS * 2, 0);
    const std::vector<int>& s = e.store;
    for (size_t p = std::max<size_t>(from, 3); p < s.size(); ++p) {
        if (s[p] < 0 || s[p - 1] < 0 || s[p - 2] < 0 || s[p - 3] < 0) continue;
        uint32_t* slot = &e.sidx[(size_t)store_hash(s[p - 3], s[p - 2], s[p - 1], s[p]) * 2];
        if (slot[0] == (uint32_t)p + 1) continue;
        slot[1] = slot[0]; slot[0] = (uint32_t)p + 1;
    }
}
// Like find_draft, but in the store: the longest stored occurrence of (end of history + pending token), and what followed.
static int find_store(Engine& e, const std::vector<int>& h, int next, int minm, int maxk, int* d, int* mlen) {
    *mlen = 0;
    const int N = (int)h.size();
    if (e.store.empty() || e.sidx.empty() || N < 3) return 0;
    const std::vector<int>& s = e.store;
    const uint32_t* slot = &e.sidx[(size_t)store_hash(h[N - 3], h[N - 2], h[N - 1], next) * 2];
    int best = 0, bp = -1;
    for (int c = 0; c < 2; ++c) {
        if (!slot[c]) continue;
        const int p = (int)slot[c] - 1;
        if (p >= (int)s.size() || s[p] != next) continue;
        int m = 1;
        while (m < 48 && m <= N && p - m >= 0 && s[p - m] == h[N - m]) ++m;
        if (m > best) { best = m; bp = p; }
    }
    *mlen = best;
    if (best < minm) return 0;
    int k = 0;
    for (size_t q = (size_t)bp + 1; q < s.size() && k < maxk && s[q] >= 0; ++q) d[k++] = s[q];
    return k;
}
// Appends token runs (negative values separate runs) and a final separator. Returns the store size in tokens.
SPW_API int spw_store_add(void* h, const int* toks, int n) {
    Engine& e = *(Engine*)h;
    if (n <= 0) return (int)e.store.size();
    if (e.store.size() + (size_t)n + 1 > STORE_MAX) {       // drop the oldest half, rebuild the index
        size_t cut = e.store.size() / 2;
        while (cut < e.store.size() && e.store[cut] >= 0) ++cut;
        e.store.erase(e.store.begin(), e.store.begin() + std::min(cut + 1, e.store.size()));
        std::fill(e.sidx.begin(), e.sidx.end(), 0u);
        store_index(e, 0);
    }
    const size_t from = e.store.size();
    e.store.insert(e.store.end(), toks, toks + n);
    e.store.push_back(-1);
    store_index(e, from);
    return (int)e.store.size();
}
SPW_API void spw_store_clear(void* h) {
    Engine& e = *(Engine*)h;
    e.store.clear();
    std::fill(e.sidx.begin(), e.sidx.end(), 0u);
}
// out[0..4) = store bursts, drafted, accepted, tokens in the store. min_match > 0 sets the match length a store draft needs.
SPW_API void spw_store_stats(void* h, long long* out, int min_match) {
    Engine& e = *(Engine*)h;
    if (min_match > 0) e.store_minm = min_match;
    out[0] = e.st_sbursts; out[1] = e.st_sdrafted; out[2] = e.st_saccepted; out[3] = (long long)e.store.size();
}

// ---------------------------------------------------------------- generation with verified drafts
// Invariant (same as spw_generate): the last token written to out has been sampled but not yet run through the model.
static int mtp_draft(Engine& e, int next, int K, float cmin, int* out, float* outv, float* csum);
static int generate_spec(Engine& e, int n_max, const SampleCfg& c, const int* stop, int n_stop, int* out,
                         spw_token_cb cb, void* user) {
    if (!burst_alloc(e)) return -1;
    Burst& b = *e.bu;
    const bool greedy = c.temp <= 0.f || c.top_k == 1;
    auto is_stop = [&](int t) { for (int i = 0; i < n_stop; ++i) if (stop[i] == t) return true; return false; };
    CKI(cudaMemcpyAsync(e.h_topv, e.tv3, TOPK * 4, cudaMemcpyDeviceToHost, e.s));
    CKI(cudaMemcpyAsync(e.h_topi, e.ti3, TOPK * 4, cudaMemcpyDeviceToHost, e.s));
    CKI(cudaStreamSynchronize(e.s));
    int next = sample(e, e.h_topv, e.h_topi, c);
    int n = 0, kcap = 8, minm = e.spec_minm, d[BURST_MAX], mskip = 0, mfail = 0, mk = e.mtp_kmax;
    double ema = 0.6;
    const bool use_mtp = (e.spec & 2) && e.has_mtp && e.mtp_on;
    while (true) {
        out[n++] = next;
        bool stopped = is_stop(next);
        if (cb && cb(next, user)) stopped = true;
        if (stopped || n >= n_max) break;
        if (e.hpos + 1 > e.ctx) { g_err = "context full"; break; }
        e.htoks.resize(e.hpos);
        int room = std::min(std::min(BURST_MAX - 1, e.ctx - e.hpos - 1), n_max - n), mlen = 0;
        int k = (e.spec & 1) && room >= e.spec_mink ? find_draft(e.htoks, next, minm, std::min(kcap, room), d, &mlen) : 0;
        bool from_mtp = false, from_store = false;
        if (k < e.spec_mink && (e.spec & 1) && room >= e.spec_mink && !e.store.empty()) {   // nothing in the context: try the store
            int ml2 = 0;
            const int k2 = find_store(e, e.htoks, next, std::max(minm, e.store_minm), std::min(kcap, room), d, &ml2);
            k = k2 >= e.spec_mink ? k2 : 0;
            from_store = k > 0;
        }
        if (k < e.spec_mink && use_mtp && room >= e.mtp_kmin) {
            // nothing to copy: let the model's own MTP block draft, as far as it stays confident
            k = 0;
            if (mskip > 0) --mskip;
            else {
                float cs = 0.f;
                k = mtp_draft(e, next, std::min(mk, room), e.mtp_cmin, d, nullptr, &cs);
                if (k < 0) return -1;
                // Worth a burst? In plain-step units a burst of k+1 tokens costs about 1.57 + 0.083 k and each draft
                // step 0.07; it yields the pending token's successor plus the expected accepted drafts.
                const double cost = 1.57 + 0.083 * k + 0.07 * (k + 1);
                if (k < 1 || cost > e.mtp_gain * (1.0 + cs)) { e.st_mwasted += k + 1; k = 0; mfail = std::min(mfail + 1, 3); mskip = 1 << mfail; }
                else { from_mtp = true; mfail = 0; }
            }
        }
        if (k < (from_mtp ? 1 : e.spec_mink)) {              // plain step
            e.h_tok[0] = next;
            CKI(cudaMemcpyAsync(e.toks + e.hpos, e.h_tok, 4, cudaMemcpyHostToDevice, e.s));
            CKI(cudaGraphLaunch(e.g_full, e.s));
            e.htoks.push_back(next);
            e.hpos += 1;
            CKI(cudaMemcpyAsync(e.h_topv, e.tv3, TOPK * 4, cudaMemcpyDeviceToHost, e.s));
            CKI(cudaMemcpyAsync(e.h_topi, e.ti3, TOPK * 4, cudaMemcpyDeviceToHost, e.s));
            CKI(cudaStreamSynchronize(e.s));
            next = sample(e, e.h_topv, e.h_topi, c);
            e.st_singles++;
            continue;
        }
        // burst: [next, d0 .. d(k-1)] in one pass
        e.h_tok[0] = next;
        memcpy(e.h_tok + 1, d, (size_t)k * 4);
        CKI(cudaMemcpyAsync(e.toks + e.hpos, e.h_tok, (size_t)(k + 1) * 4, cudaMemcpyHostToDevice, e.s));
        if (burst_forward(e, k + 1, 0, greedy) != 0) return -1;
        int acc = 0, corr = -1;
        for (; acc < k; ++acc) {
            int s = sample(e, b.h_tv + acc * TOPK, b.h_ti + acc * TOPK, c);
            if (s != d[acc]) { corr = s; break; }
        }
        if (from_mtp) { e.st_mbursts++; e.st_mdrafted += k; e.st_maccepted += acc; }
        else if (from_store) { e.st_sbursts++; e.st_sdrafted += k; e.st_saccepted += acc; }
        else { e.st_bursts++; e.st_drafted += k; e.st_accepted += acc; }
        int keep = 0; bool done = false;                    // keep = drafts that stay run through the model
        for (int i = 0; i < acc; ++i) {
            out[n++] = d[i];
            bool st = is_stop(d[i]);
            if (cb && cb(d[i], user)) st = true;
            if (st || n >= n_max) { done = true; keep = i; break; }
            keep = i + 1;
        }
        e.htoks.push_back(next); e.htoks.insert(e.htoks.end(), d, d + keep);
        if (burst_commit(e, k + 1, keep + 1) != 0) return -1;
        if (from_mtp) {                                     // longer drafts while they keep being accepted whole
            if (acc == k && k == mk) mk = std::min(mk + 2, BURST_MAX_K); else if (acc * 2 < k) mk = std::max(e.mtp_kmax / 2, mk - 2);
        } else {
            ema = 0.7 * ema + 0.3 * ((double)acc / k);
            if (acc == k) kcap = std::min(kcap * 2, BURST_MAX - 1); else kcap = std::max(8, std::min(kcap, 2 * acc + 4));
            if (ema < 0.3 && minm < 16) ++minm; else if (ema > 0.6 && minm > e.spec_minm) --minm;
        }
        if (done) break;
        next = acc == k ? sample(e, b.h_tv + k * TOPK, b.h_ti + k * TOPK, c) : corr;
    }
    return n;
}
// mode bits: 1 = copy drafts, 2 = MTP drafts (needs the block loaded), both verified in bursts. 0 = off.
// min_match: tokens of context that must match before a copy draft.
SPW_API void spw_set_spec(void* h, int mode, int min_match) {
    Engine& e = *(Engine*)h;
    e.spec = mode;
    if (min_match > 0) e.spec_minm = min_match;
}
// out[0..8) = copy bursts, drafted, accepted, plain steps, MTP bursts, drafted, accepted, draft steps thrown away.
SPW_API void spw_spec_stats(void* h, long long* out) {
    Engine& e = *(Engine*)h;
    out[0] = e.st_bursts; out[1] = e.st_drafted; out[2] = e.st_accepted; out[3] = e.st_singles;
    out[4] = e.st_mbursts; out[5] = e.st_mdrafted; out[6] = e.st_maccepted; out[7] = e.st_mwasted;
}
SPW_API int spw_has_mtp(void* h) { Engine& e = *(Engine*)h; return e.has_mtp && e.mtp_on; }

// ---------------------------------------------------------------- MTP drafts (experimental, SPW_MTP=1)
// K draft tokens after the pending token `next` (sampled, not yet run through the model). The trunk state is untouched;
// the MTP block's cache entries from pos onward are overwritten by catch-up when those positions are really run.
static int mtp_draft(Engine& e, int next, int K, float cmin, int* out, float* outv, float* csum) {
    // Returns how many tokens were drafted. Each token's chance of being right comes from its margin (top-1 minus top-2
    // logit; table measured on prose, code and reasoning). Drafting stops before the token that takes the chance of the
    // whole draft being right under cmin (cmin < 0: never stop). *csum = expected number of accepted draft tokens.
    cudaStream_t s = e.s;
    K = std::min(K, BURST_MAX_K);
    e.h_tok[0] = next; e.h_tok[1] = e.hpos; e.h_tok[2] = 0;
    CKI(cudaMemcpyAsync(e.mtok, e.h_tok, 4, cudaMemcpyHostToDevice, s));
    CKI(cudaMemcpyAsync(e.mpos, e.h_tok + 1, 4, cudaMemcpyHostToDevice, s));
    CKI(cudaMemcpyAsync(e.mstep, e.h_tok + 2, 4, cudaMemcpyHostToDevice, s));
    CKI(cudaMemcpyAsync(e.mdh, e.mh, 2048 * 4, cudaMemcpyDeviceToDevice, s));
    if (e.mtp_base > 0) {                       // candidates of the reduced head: add tokens new to the context
        if (e.msynced > e.htoks.size()) e.msynced = 0;
        const int n0 = e.mext_n;
        auto add = [&](int t) { if (t >= e.mtp_base && !e.mseen[t] && e.mext_n < EXT_CAP) { e.mseen[t] = 1; e.h_ext[e.mext_n++] = t; } };
        for (; e.msynced < e.htoks.size(); ++e.msynced) add(e.htoks[e.msynced]);
        add(next);
        if (e.mext_n > n0) {
            CKI(cudaStreamSynchronize(s));
            CKI(cudaMemcpy(e.mext + n0, e.h_ext.data() + n0, (size_t)(e.mext_n - n0) * 4, cudaMemcpyHostToDevice));
            CKI(cudaMemcpy(e.mnext, &e.mext_n, 4, cudaMemcpyHostToDevice));
        }
    }
    if (!e.g_mtp) {
        cudaGraph_t gr;
        CKI(cudaStreamSynchronize(s));
        CKI(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        mtp_input(e, e.mtok, nullptr, e.mdh);
        mtp_block(e, e.mpos, false);
        k_save_h<<<8, 256, 0, s>>>(e.u2, e.ssp, e.eps, e.mdh);
        if (e.mtp_base > 0) {
            k_head_sub<<<std::min(4096, (e.mtp_base + EXT_CAP + 7) / 8), 256, 0, s>>>(e.head, e.t_head, e.mtp_base, e.mext, e.mnext,
                                                                                    e.u2, e.sxr, e.ssp, e.eps, e.hl);
            k_top2<<<1, 1024, 0, s>>>(e.hl, e.mtp_base, e.mnext, e.mext, e.mov, e.moi);
        } else {
            MV hm{};
            hm.W[0] = e.head; hm.ty[0] = e.t_head; hm.rows[0] = e.n_vocab; hm.y[0] = e.hl; hm.n = 1; hm.ssp = e.ssp; hm.eps = e.eps;
            k_mv<8><<<(e.n_vocab + 7) / 8, 256, 0, s>>>(hm, e.u2, e.sxr);
            k_top2<<<1, 1024, 0, s>>>(e.hl, e.n_vocab, nullptr, nullptr, e.mov, e.moi);
        }
        k_mtp_next<<<1, 32, 0, s>>>(e.moi, e.mov, e.mtok, e.mlist, e.mlv, e.mstep, e.mpos);
        CKI(cudaStreamEndCapture(s, &gr));
        CKI(cudaGraphInstantiate(&e.g_mtp, gr, 0));
        cudaGraphDestroy(gr);
    }
    int k = 0;
    float c = 1.f, cs = 0.f;
    for (int i = 0; i < K; ++i) {
        CKI(cudaGraphLaunch(e.g_mtp, s));
        CKI(cudaMemcpyAsync(e.h_topi, e.mlist + i, 4, cudaMemcpyDeviceToHost, s));
        CKI(cudaMemcpyAsync(e.h_topv, e.mlv + i, 4, cudaMemcpyDeviceToHost, s));
        CKI(cudaStreamSynchronize(s));
        const float mg = e.h_topv[0];
        c *= mg < 0.25f ? 0.33f : mg < 0.5f ? 0.40f : mg < 1.f ? 0.54f : mg < 1.5f ? 0.62f : mg < 2.f ? 0.68f : mg < 3.f ? 0.87f
           : mg < 5.f ? 0.95f : 0.995f;
        if (cmin >= 0.f && c < cmin) break;
        out[k] = e.h_topi[0];
        if (outv) outv[k] = mg;
        cs += c;
        ++k;
    }
    if (csum) *csum = cs;
    CKI(cudaGetLastError());
    return k;
}
