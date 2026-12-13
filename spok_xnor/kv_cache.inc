// =========================================================
// kv_cache.inc — Inference autoregresif dengan KV cache
// =========================================================
// Mencakup M1 (softcap), M2 (sink), M3 (forget decay), M4 (gate).
// Asumsi: token-shift OFF (default). Bila ON, cache x_{t-1} per layer.
// =========================================================

struct KVCacheLayer {
    std::vector<float> k;      // (MAXLEN * dim) post-rope post-QK-norm
    std::vector<float> v;      // (MAXLEN * dim)
    std::vector<float> csum;   // (heads * MAXLEN) cumsum log-sigmoid forget
    std::vector<float> n1_prev;   // [TOKENSHIFT] n1 dari token sebelumnya
    bool has_n1_prev = false;
    int len = 0;
    void init(int d, int h, int max_len) {
        k.assign((size_t)max_len * d, 0.0f);
        v.assign((size_t)max_len * d, 0.0f);
        csum.assign((size_t)h * max_len, 0.0f);
        n1_prev.assign(d, 0.0f);
        has_n1_prev = false;
        len = 0;
    }
    void reset() { len = 0; has_n1_prev = false; }
};

struct KVCache {
    std::vector<KVCacheLayer> layers;
    int seq_len = 0, dim = 0, heads = 0, head_dim = 0;
    bool valid = false;

    void init(int num_blocks, int d, int h) {
        dim = d; heads = h; head_dim = (h>0)?(d/h):0;
        layers.resize(num_blocks);
        for (auto& L : layers) L.init(d, h, MAXLEN);
        seq_len = 0; valid = true;
    }
    void reset() { for (auto& L : layers) L.reset(); seq_len = 0; }
    bool can_append() const { return valid && seq_len < MAXLEN; }
};
static KVCache g_kv_cache;

// =========================================================
// Forward satu token melalui seluruh model, mengisi cache.
// out_logits berukuran vocab_size. Mengembalikan true bila sukses.
// =========================================================
static bool kv_forward_one_token(int token_id, std::vector<float>& out_logits) {
    if (!MODERN_ENABLE) return false;
    // [MOE] Kompatibel via forward_no_cache (top-K aware)
    // [TOKENSHIFT] Didukung via KVCacheLayer::n1_prev
    if (!g_kv_cache.valid || g_kv_cache.seq_len >= MAXLEN) return false;
    if (g_model.vocab_size <= 0 || g_model.dim <= 0) return false;

    const int D = g_model.dim;
    const int V = g_model.vocab_size;
    const int H = g_kv_cache.heads;
    const int hd = g_kv_cache.head_dim;
    const int t = g_kv_cache.seq_len;
    out_logits.assign(V, 0.0f);

    // ---- 1. Embedding + posisi ----
    std::vector<float> x(D, 0.0f);
    {
        int sid = g_model.safe_id(token_id);
        std::copy(&g_model.embed[(size_t)sid * D],
                  &g_model.embed[(size_t)sid * D] + D, x.begin());
        int pos = std::min(t, MAXLEN - 1);
        const float* pe = &g_model.pos_embed[(size_t)pos * D];
        for (int d = 0; d < D; d++) x[d] += pe[d];
    }

    // ---- 2. Loop per block ----
    for (int b = 0; b < g_model.num_blocks; b++) {
        auto& B = g_model.blocks[b];
        auto& A = B.attn;
        auto& C = g_kv_cache.layers[b];
        if (C.len != t) { g_kv_cache.reset(); return false; }

        // 2a. pre-norm
        std::vector<float> n1(D, 0.0f);
        B.ln1.forward(x.data(), n1.data());

        // 2b. forget logit untuk token ini
        std::vector<float> zf(H, 0.0f);
        A.kit.forget.forward(n1.data(), zf.data());
        // 2c. cumsum per head
        for (int h = 0; h < H; h++) {
            float z = zf[h];
            z = std::min(std::max(z, -MODERN_FORGET_Z_CLAMP), MODERN_FORGET_Z_CLAMP);
            float lf = modern::mlogsig(z);
            float prev = (t > 0) ? C.csum[(size_t)h * MAXLEN + (t-1)] : 0.0f;
            C.csum[(size_t)h * MAXLEN + t] = prev + lf;
        }

        // 2d. gate value
        std::vector<float> gval(D, 1.0f);
        if (A.kit.use_gate) {
            std::vector<float> zg(D, 0.0f);
            A.kit.gate.forward(n1.data(), zg.data());
            for (int d = 0; d < D; d++)
                gval[d] = MODERN_GATE_SCALE * modern::msigmoid(zg[d]);
        }

        // 2e. QKV projection — token-shift via akses langsung shift.mu
        //     Konsisten dengan training: y_t = μ·n1_t + (1-μ)·n1_{t-1}, n1_{-1}=0
        //     Forgetting & gate tetap dari n1 unshifted (sesuai desain AttentionKit).
        std::vector<float> q(D, 0.0f), k_new(D, 0.0f), v_new(D, 0.0f);
        std::vector<float> n1_for_qkv;
        const float* xp_attn = n1.data();
        if (A.kit.use_shift) {
            A.kit.shift.refresh_mu();   // idempoten — mu = sigmoid(th), aman per-token
            n1_for_qkv.resize(D);
            for (int d = 0; d < D; d++) {
                float prev = C.has_n1_prev ? C.n1_prev[d] : 0.0f;
                float m = A.kit.shift.mu[d];
                n1_for_qkv[d] = m * n1[d] + (1.0f - m) * prev;
            }
            xp_attn = n1_for_qkv.data();
            std::copy(n1.begin(), n1.end(), C.n1_prev.begin());
            C.has_n1_prev = true;
        }
        A.q_proj.forward(xp_attn, q.data());
        A.k_proj.forward(xp_attn, k_new.data());
        A.v_proj.forward(xp_attn, v_new.data());


        // 2f. RoPE di posisi t
        A._ensure_rope_cache(t + 1);
        {
            int half = hd / 2;
            if (half > 0) for (int h = 0; h < H; h++) for (int i = 0; i < hd; i += 2) {
                int ic = i / 2;
                float c = A.rope_cos_c[(size_t)t * half + ic];
                float s = A.rope_sin_c[(size_t)t * half + ic];
                int idx = h * hd + i;
                float q0 = q[idx], q1 = q[idx+1];
                q[idx]   = q0 * c - q1 * s;
                q[idx+1] = q0 * s + q1 * c;
                float k0 = k_new[idx], k1 = k_new[idx+1];
                k_new[idx]   = k0 * c - k1 * s;
                k_new[idx+1] = k0 * s + k1 * c;
            }
        }
        // 2g. QK norm per head
        for (int h = 0; h < H; h++) {
            int off = h * hd;
            float sq = 0.0f, sk = 0.0f;
            for (int d = 0; d < hd; d++) {
                sq += q[off+d] * q[off+d];
                sk += k_new[off+d] * k_new[off+d];
            }
            float rq = std::sqrt(sq / hd + RMSNORM_EPS);
            float rk = std::sqrt(sk / hd + RMSNORM_EPS);
            if (rq < RMSNORM_EPS) rq = RMSNORM_EPS;
            if (rk < RMSNORM_EPS) rk = RMSNORM_EPS;
            float iq = 1.0f / rq, ik = 1.0f / rk;
            for (int d = 0; d < hd; d++) {
                int gi = h * hd + d;
                q[off+d]     = A.qn_gamma[gi] * q[off+d]     * iq;
                k_new[off+d] = A.kn_gamma[gi] * k_new[off+d] * ik;
            }
        }

        // 2h. Append ke cache
        {
            size_t ko = (size_t)t * D;
            std::copy(k_new.begin(), k_new.end(), &C.k[ko]);
            std::copy(v_new.begin(), v_new.end(), &C.v[ko]);
        }

        // 2i. Attention: Q_new vs seluruh cache K[0..t]
        const int L = t + 1;
        const float invsd = 1.0f / std::sqrt((float)hd);
        const float CAP = MODERN_ATTN_LOGIT_CAP;
        const int S = MODERN_SINK_TOKENS;
        std::vector<float> ao(D, 0.0f);

        for (int h = 0; h < H; h++) {
            std::vector<float> srow(L, 0.0f);
            const float* qh = &q[h * hd];
            for (int j = 0; j < L; j++) {
                const float* kh = &C.k[(size_t)j * D + h * hd];
                float raw = 0.0f;
                for (int d = 0; d < hd; d++) raw += qh[d] * kh[d];
                raw *= invsd;
                float cr = modern::msoftcap(raw, CAP);
                float bias = 0.0f;
                if (A.kit.use_forget && j >= S) {
                    float df = C.csum[(size_t)h * MAXLEN + t] -
                               C.csum[(size_t)h * MAXLEN + j];
                    bias = std::max(df, -MODERN_DECAY_MAX);
                }
                srow[j] = cr + bias;
            }
            float sl = A.kit.use_sink ? A.kit.sink[h] : -1e9f;
            float mx = sl;
            for (int j = 0; j < L; j++) if (srow[j] > mx) mx = srow[j];
            float sum = A.kit.use_sink ? std::exp(sl - mx) : 0.0f;
            for (int j = 0; j < L; j++) { srow[j] = std::exp(srow[j] - mx); sum += srow[j]; }
            float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;
            for (int j = 0; j < L; j++) srow[j] *= inv;
            // agregasi V
            for (int d = 0; d < hd; d++) {
                float val = 0.0f;
                for (int j = 0; j < L; j++)
                    val += srow[j] * C.v[(size_t)j * D + h * hd + d];
                ao[h * hd + d] = val;
            }
        }

        // 2j. gate apply
        std::vector<float> gated(D, 0.0f);
        for (int d = 0; d < D; d++) gated[d] = ao[d] * gval[d];

        // 2k. out_proj
        std::vector<float> attn_out(D, 0.0f);
        A.out_proj.forward(gated.data(), attn_out.data());

        // 2l. residual + LayerScale
        std::vector<float> res(D, 0.0f);
        for (int d = 0; d < D; d++) res[d] = x[d] + B.attn_scale[d] * attn_out[d];

        // 2m. FFN (dense atau MoE top-K, via forward_no_cache)
        std::vector<float> n2(D, 0.0f);
        B.ln2.forward(res.data(), n2.data());
        std::vector<float> fo(D, 0.0f);
        if (MOE_ENABLE) {
            B.moe_ffn.forward_no_cache(n2.data(), 1, fo.data());
        } else {
            std::vector<float> hid(std::max(1, B.ffn.fc1.out_dim));
            B.ffn.forward(n2.data(), fo.data(), hid);
        }
        for (int d = 0; d < D; d++) x[d] = res[d] + B.ffn_scale[d] * fo[d];

        C.len = t + 1;
    }

    // ---- 3. Final norm + LM head ----
    std::vector<float> fn(D, 0.0f);
    g_model.final_ln.forward(x.data(), fn.data());
    g_model.lm_head.forward(fn.data(), out_logits.data());
    modern::LogitGuard::forward(out_logits.data(), V);

    g_kv_cache.seq_len = t + 1;
    return true;
}

// =========================================================
// spok_generate_kv — API identik dengan spok_generate lama.
// Tidak slide; generation berhenti bila cache penuh (MAXLEN).
// =========================================================
EXPORT int spok_generate_kv(const int* prompt_ids, int prompt_len,
                            int* out_ids, int max_new_tokens) {
    if (!prompt_ids || prompt_len <= 0 || !out_ids || max_new_tokens <= 0) return 0;
    if (g_model.vocab_size <= 0 || g_tokenizer.id2word.empty()) return 0;

    const int V = g_model.vocab_size;
    const int eos = (eos_id() >= 0 && eos_id() < V) ? eos_id() : 0;
    int limit = std::min(max_new_tokens, samp_max_new_tokens());
    if (limit <= 0) limit = 1;

    g_kv_cache.init(g_model.num_blocks, g_model.dim,
                    g_model.blocks.empty() ? 1 : g_model.blocks[0].attn.num_heads);

    // Prefill prompt (token per token)
    std::vector<float> logits;
    int start = std::max(0, prompt_len - MAXLEN);
    for (int i = start; i < prompt_len; i++) {
        int id = prompt_ids[i];
        if (id < 0 || id >= V) id = 0;
        if (!kv_forward_one_token(id, logits)) { g_kv_cache.reset(); return 0; }
    }

    std::unordered_set<int> seen(prompt_ids + start, prompt_ids + prompt_len);
    int produced = 0;

    for (int step = 0; step < limit; step++) {
        if (g_kv_cache.seq_len >= MAXLEN) break;   // stop, cache penuh

        // Sampling (identik dengan spok_generate)
        const float rep_pen  = samp_rep_penalty();
        const float temp     = std::max(samp_temperature(), 1e-3f);
        const int   top_k    = samp_top_k();
        const float top_p    = samp_top_p();
        const int   min_new  = samp_min_new_tokens();
        const float min_conf = samp_min_confidence();

        std::vector<float> sc(V);
        for (int v = 0; v < V; v++) {
            float s = logits[v];
            if (v != eos && seen.count(v)) s = (s > 0.0f) ? s / rep_pen : s * rep_pen;
            sc[v] = s;
        }
        sc[0] = -1e9f;
        if (V > 1) sc[1] = -1e9f;
        if (produced < min_new && eos < V) sc[eos] = -1e9f;
        for (auto& s : sc) s /= temp;

        if (top_k > 0 && top_k < V) {
            std::vector<int> order(V);
            for (int v = 0; v < V; v++) order[v] = v;
            std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                              [&](int a, int b) { return sc[a] > sc[b]; });
            float thr = sc[order[top_k - 1]];
            for (int v = 0; v < V; v++) if (sc[v] < thr) sc[v] = -1e9f;
        }

        int best = 0; float conf = 0.0f;
        if (samp_sample_mode() != 0) {
            float mx = -1e9f;
            for (int v = 0; v < V; v++) mx = std::max(mx, sc[v]);
            float sum = 0; std::vector<float> probs(V);
            for (int v = 0; v < V; v++) { probs[v] = std::exp(sc[v] - mx); sum += probs[v]; }
            if (sum > 0 && std::isfinite(sum)) {
                for (int v = 0; v < V; v++) probs[v] /= sum;
                if (top_p > 0.0f && top_p < 1.0f) {
                    std::vector<int> order(V);
                    for (int v = 0; v < V; v++) order[v] = v;
                    std::sort(order.begin(), order.end(),
                              [&](int a, int b) { return probs[a] > probs[b]; });
                    float cum = 0; int keep = V;
                    for (int i = 0; i < V; i++) {
                        cum += probs[order[i]];
                        if (cum >= top_p) { keep = i + 1; break; }
                    }
                    if (keep <= 0) keep = 1;
                    std::vector<bool> mask(V, false);
                    for (int i = 0; i < keep; i++) mask[order[i]] = true;
                    float new_sum = 0;
                    for (int v = 0; v < V; v++) {
                        if (!mask[v]) probs[v] = 0.0f; else new_sum += probs[v];
                    }
                    if (new_sum > 0)
                        for (int v = 0; v < V; v++) probs[v] /= new_sum;
                }
                // [FIX] Non-deterministic seed: per-call counter + wall-clock
                // entropy + context hash + step. Sama seperti spok_generate.
                static uint32_t s_kv_call_counter = 0;
                uint32_t call_id = s_kv_call_counter++;
                uint32_t entropy = (uint32_t)std::chrono::steady_clock::now()
                                       .time_since_epoch().count();
                uint32_t seed = 0x1234ABCDu;
                for (int id : seen) seed = seed * 31u + (uint32_t)id;
                seed ^= (uint32_t)(step * 7777);
                seed ^= call_id * 2654435761u;
                seed ^= entropy;
                std::mt19937 sampler(seed);
                std::uniform_real_distribution<float> uni(0.0f, 1.0f);
                float r = uni(sampler);
                float cum = 0;
                for (int v = 0; v < V; v++) { cum += probs[v]; if (r <= cum) { best = v; break; } }
                conf = probs[best];
            } else {
                float mx2 = -1e9f;
                for (int v = 0; v < V; v++) if (sc[v] > mx2) { mx2 = sc[v]; best = v; }
            }
        } else {
            float mx = -1e9f;
            for (int v = 0; v < V; v++) if (sc[v] > mx) { mx = sc[v]; best = v; }
            float sum = 0;
            for (int v = 0; v < V; v++) sum += std::exp(sc[v] - mx);
            conf = (sum > 0 && std::isfinite(sum)) ? std::exp(sc[best] - mx) / sum : 0.0f;
        }

        if (best == eos) break;
        if (produced >= min_new && conf < min_conf) break;
        out_ids[produced++] = best;
        seen.insert(best);
        if (!kv_forward_one_token(best, logits)) break;
    }

    g_kv_cache.reset();
    return produced;
}