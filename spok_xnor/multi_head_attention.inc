// =========================================================
// MULTI-HEAD ATTENTION (guarded + RoPE cache + causal mask + P0 cache)
// =========================================================
struct MHAActivations {
    std::vector<float> q, k, v;        // post-rope post-QK-norm
    std::vector<float> q_rope, k_rope; // pre-QK-norm (untuk _qk_norm_bwd)
    std::vector<float> ao, gated;
    std::vector<float> xp;
    DropoutMask qkv_drop;              // [DROPOUT] shared mask untuk q,k,v
    int seq_len = 0;
    bool valid = false;
    void clear() { valid = false; seq_len = 0; qkv_drop.clear(); }
};

struct MultiHeadAttention {
    Linear q_proj, k_proj, v_proj, out_proj;
    int num_heads = 0, head_dim = 0, dim = 0;
    std::vector<float> qn_gamma, kn_gamma;
    std::vector<float> m_qn, v_qn, m_kn, v_kn;
    std::vector<float> g_qn, g_kn;
    float b1t_qk = 1.0f, b2t_qk = 1.0f;

    mutable modern::AttentionKit kit;
    mutable std::vector<float> rope_cos_c, rope_sin_c;
    mutable int rope_cached_len = -1;

    void init(int d, int heads, std::mt19937& rng) {
        dim = std::max(0, d); num_heads = std::max(1, heads);
        if (dim % num_heads != 0) {
            SPOK_GUARD_MSG("MHA.init", "dim % heads != 0 -> paksa num_heads=1");
            num_heads = 1;
        }
        head_dim = (num_heads > 0) ? (dim / num_heads) : 0;
        q_proj.init(d, d, rng); k_proj.init(d, d, rng); v_proj.init(d, d, rng);
        out_proj.init_scaled(d, d, rng, RESIDUAL_SCALE);
        qn_gamma.assign(dim, 1.0f); kn_gamma.assign(dim, 1.0f);
        m_qn.assign(dim, 0.0f); v_qn.assign(dim, 0.0f);
        m_kn.assign(dim, 0.0f); v_kn.assign(dim, 0.0f);
        g_qn.assign(dim, 0.0f); g_kn.assign(dim, 0.0f);
        b1t_qk = 1.0f; b2t_qk = 1.0f;
        kit.init(dim, num_heads, rng);
        rope_cached_len = -1;
    }

    void _ensure_rope_cache(int seq_len) const {
        int half = head_dim / 2;
        if (half <= 0) return;
        int need = std::max(seq_len, MAXLEN);
        if (need <= rope_cached_len) return;
        int old_len = (rope_cached_len < 0) ? 0 : rope_cached_len;
        rope_cos_c.resize((size_t)need * half);
        rope_sin_c.resize((size_t)need * half);
        for (int t = old_len; t < need; t++) {
            for (int i = 0; i < half; i++) {
                int i2 = i * 2;
                float angle = t / std::pow(10000.0f, (float)i2 / head_dim);
                rope_cos_c[(size_t)t * half + i] = std::cos(angle);
                rope_sin_c[(size_t)t * half + i] = std::sin(angle);
            }
        }
        rope_cached_len = need;
    }

    void _proj(const float* x, int seq_len, std::vector<float>& q,
               std::vector<float>& k, std::vector<float>& v) const {
        int td = dim;
        q.assign((size_t)seq_len * td, 0.0f);
        k.assign((size_t)seq_len * td, 0.0f);
        v.assign((size_t)seq_len * td, 0.0f);
        for (int t = 0; t < seq_len; t++) {
            q_proj.forward(&x[t * td], &q[t * td]);
            k_proj.forward(&x[t * td], &k[t * td]);
            v_proj.forward(&x[t * td], &v[t * td]);
        }
    }

    void apply_rope(std::vector<float>& q, std::vector<float>& k, int seq_len, int hd, int nh, int td) const {
        _ensure_rope_cache(seq_len);
        int half = hd / 2;
        if (half <= 0 || rope_cached_len < seq_len) return;
        for (int t = 0; t < seq_len; t++) {
            for (int h = 0; h < nh; h++) {
                for (int i = 0; i < hd; i += 2) {
                    int ic = i / 2;
                    float cos_a = rope_cos_c[(size_t)t * half + ic];
                    float sin_a = rope_sin_c[(size_t)t * half + ic];
                    int idx = t * td + h * hd + i;
                    float q0 = q[idx], q1 = q[idx+1];
                    q[idx]   = q0 * cos_a - q1 * sin_a;
                    q[idx+1] = q0 * sin_a + q1 * cos_a;
                    float k0 = k[idx], k1 = k[idx+1];
                    k[idx]   = k0 * cos_a - k1 * sin_a;
                    k[idx+1] = k0 * sin_a + k1 * cos_a;
                }
            }
        }
    }

    void _rope_inv(std::vector<float>& g, int seq_len) const {
        int hd = head_dim, nh = num_heads, td = dim;
        _ensure_rope_cache(seq_len);
        int half = hd / 2;
        if (half <= 0 || rope_cached_len < seq_len) return;
        for (int t = 0; t < seq_len; t++)
            for (int h = 0; h < nh; h++)
                for (int i = 0; i < hd; i += 2) {
                    int ic = i / 2;
                    float c = rope_cos_c[(size_t)t * half + ic];
                    float s = rope_sin_c[(size_t)t * half + ic];
                    int idx = t * td + h * hd + i;
                    float g0 = g[idx], g1 = g[idx+1];
                    g[idx]   =  g0 * c + g1 * s;
                    g[idx+1] = -g0 * s + g1 * c;
                }
    }

    void _qk_norm_fwd(std::vector<float>& q, std::vector<float>& k, int seq_len) const {
        int hd = head_dim, nh = num_heads, td = dim;
        for (int t = 0; t < seq_len; t++) {
            for (int h = 0; h < nh; h++) {
                int off = t * td + h * hd;
                float sq = 0.0f, sk = 0.0f;
                for (int d = 0; d < hd; d++) { sq += q[off+d] * q[off+d]; sk += k[off+d] * k[off+d]; }
                float rms_q = std::sqrt(sq / hd + RMSNORM_EPS);
                float rms_k = std::sqrt(sk / hd + RMSNORM_EPS);
                if (rms_q < RMSNORM_EPS) rms_q = RMSNORM_EPS;
                if (rms_k < RMSNORM_EPS) rms_k = RMSNORM_EPS;
                float inv_q = 1.0f / rms_q;
                float inv_k = 1.0f / rms_k;
                for (int d = 0; d < hd; d++) {
                    int gi = h * hd + d;
                    q[off+d] = qn_gamma[gi] * q[off+d] * inv_q;
                    k[off+d] = kn_gamma[gi] * k[off+d] * inv_k;
                }
            }
        }
    }

    void _qk_norm_bwd(const std::vector<float>& q_rope, const std::vector<float>& k_rope,
                      std::vector<float>& dq, std::vector<float>& dk,
                      int seq_len, float lr) {
        (void)lr;
        int hd = head_dim, nh = num_heads, td = dim;
        for (int t = 0; t < seq_len; t++) {
            for (int h = 0; h < nh; h++) {
                int off = t * td + h * hd;
                float sq = 0.0f;
                for (int d = 0; d < hd; d++) sq += q_rope[off+d] * q_rope[off+d];
                float rms = std::sqrt(sq / hd + RMSNORM_EPS);
                if (rms < RMSNORM_EPS) rms = RMSNORM_EPS;
                float inv = 1.0f / rms;
                float inv3 = inv / (rms * rms);
                for (int d = 0; d < hd; d++) {
                    int gi = h * hd + d;
                    float gg = dq[off+d] * q_rope[off+d] * inv;
                    if (grad_ok(gg)) g_qn[gi] += gg;
                }
                float dot = 0.0f;
                for (int d = 0; d < hd; d++) dot += dq[off+d] * qn_gamma[h*hd+d] * q_rope[off+d];
                for (int d = 0; d < hd; d++) {
                    int gi = h * hd + d;
                    dq[off+d] = dq[off+d] * qn_gamma[gi] * inv - q_rope[off+d] * inv3 * dot / hd;
                }
                float sk = 0.0f;
                for (int d = 0; d < hd; d++) sk += k_rope[off+d] * k_rope[off+d];
                float rmsk = std::sqrt(sk / hd + RMSNORM_EPS);
                if (rmsk < RMSNORM_EPS) rmsk = RMSNORM_EPS;
                float invk = 1.0f / rmsk;
                float invk3 = invk / (rmsk * rmsk);
                for (int d = 0; d < hd; d++) {
                    int gi = h * hd + d;
                    float gg = dk[off+d] * k_rope[off+d] * invk;
                    if (grad_ok(gg)) g_kn[gi] += gg;
                }
                float dotk = 0.0f;
                for (int d = 0; d < hd; d++) dotk += dk[off+d] * kn_gamma[h*hd+d] * k_rope[off+d];
                for (int d = 0; d < hd; d++) {
                    int gi = h * hd + d;
                    dk[off+d] = dk[off+d] * kn_gamma[gi] * invk - k_rope[off+d] * invk3 * dotk / hd;
                }
            }
        }
    }

    void forward(const float* x, int seq_len, float* out, std::vector<float>& aw,
                 MHAActivations* cache = nullptr) const {
        SPOK_REQUIRE(x != nullptr && out != nullptr && seq_len > 0 && dim > 0,
                     "MHA.forward", "null/seq guard");
        if (seq_len > MAXLEN) { seq_len = MAXLEN; if (seq_len <= 0) return; }
        int td = dim;
        const float* xp = kit.prepare(x, seq_len);

        std::vector<float> q, k, v; _proj(xp, seq_len, q, k, v);
        // [DROPOUT] QKV proj dropout (shared mask, inverted)
        if (cache && cache->qkv_drop.valid
            && cache->qkv_drop.size == seq_len * td) {
            dropout_apply_inplace(q.data(), seq_len * td, cache->qkv_drop);
            dropout_apply_inplace(k.data(), seq_len * td, cache->qkv_drop);
            dropout_apply_inplace(v.data(), seq_len * td, cache->qkv_drop);
        }
        apply_rope(q, k, seq_len, head_dim, num_heads, td);
        std::vector<float> q_rope, k_rope;
        if (cache) { q_rope = q; k_rope = k; }
        _qk_norm_fwd(q, k, seq_len);

        aw.assign((size_t)seq_len * seq_len * num_heads, 0.0f);
        float invsd = 1.0f / std::sqrt((float)head_dim);
        kit.scores(q.data(), k.data(), seq_len, invsd, aw.data());

        for (float w : aw) if (!std::isfinite(w)) {
            SPOK_GUARD_MSG("MHA.forward", "attention weight non-finite -> di-nol-kan");
            std::fill(aw.begin(), aw.end(), 0.0f); break;
        }

        std::vector<float> ao((size_t)seq_len * td, 0.0f);
        for (int h = 0; h < num_heads; h++)
            for (int i = 0; i < seq_len; i++)
                for (int d = 0; d < head_dim; d++) {
                    float val = 0;
                    for (int j = 0; j <= i; j++)
                        val += aw[h*seq_len*seq_len + i*seq_len + j] * v[j*td + h*head_dim + d];
                    ao[i*td + h*head_dim + d] = val;
                }

        std::vector<float> gated((size_t)seq_len * td, 0.0f);
        kit.gate_apply(ao.data(), gated.data(), seq_len);

        for (int t = 0; t < seq_len; t++) out_proj.forward(&gated[t*td], &out[t*td]);

        if (cache) {
            cache->q = q; cache->k = k; cache->v = v;
            cache->q_rope = q_rope; cache->k_rope = k_rope;
            cache->ao = ao; cache->gated = gated;
            cache->xp.assign(xp, xp + (size_t)seq_len * td);
            cache->seq_len = seq_len;
            cache->valid = true;
        }
    }

    void backward(const float* x, const std::vector<float>& aw_in, const float* go,
                  int seq_len, float* gi, float lr,
                  const MHAActivations* cache = nullptr) {
        SPOK_REQUIRE(x != nullptr && go != nullptr && seq_len > 0 && dim > 0,
                     "MHA.backward", "null/seq guard");
        if (seq_len > MAXLEN) seq_len = MAXLEN;
        int td = dim;
        if (aw_in.size() != (size_t)seq_len * seq_len * num_heads) {
            SPOK_GUARD_MSG("MHA.backward", "aw size mismatch -> skip");
            if (gi) std::fill(gi, gi + (size_t)seq_len * td, 0.0f);
            return;
        }

        if (cache && cache->valid && cache->seq_len == seq_len &&
            (int)cache->xp.size() == seq_len * td &&
            (int)cache->q.size() == seq_len * td) {
            const std::vector<float>& q  = cache->q;
            const std::vector<float>& k  = cache->k;
            const std::vector<float>& v  = cache->v;
            const std::vector<float>& qr = cache->q_rope;
            const std::vector<float>& kr = cache->k_rope;
            const std::vector<float>& ao = cache->ao;
            const std::vector<float>& gated = cache->gated;
            const std::vector<float>& xp = cache->xp;

            std::vector<float> g_gated((size_t)seq_len * td, 0.0f);
            for (int t = 0; t < seq_len; t++)
                out_proj.backward(&gated[t*td], &go[t*td], &g_gated[t*td], lr);

            std::vector<float> gao((size_t)seq_len * td, 0.0f);
            kit.begin_backward(seq_len);
            kit.gate_backward(ao.data(), g_gated.data(), gao.data(), seq_len, lr);

            std::vector<float> dq((size_t)seq_len * td, 0.0f),
                               dk((size_t)seq_len * td, 0.0f),
                               dv((size_t)seq_len * td, 0.0f);
            float invsd = 1.0f / std::sqrt((float)head_dim);
            kit.backward_scores(q.data(), k.data(), v.data(), aw_in.data(), gao.data(),
                                seq_len, invsd, dq.data(), dk.data(), dv.data());
            kit.finish_decay_sink(seq_len, lr);

            _qk_norm_bwd(qr, kr, dq, dk, seq_len, lr);
            _rope_inv(dq, seq_len);
            _rope_inv(dk, seq_len);
            // [DROPOUT] reverse QKV dropout
            if (cache->qkv_drop.valid && cache->qkv_drop.size == seq_len * td) {
                dropout_apply_inplace(dq.data(), seq_len * td, cache->qkv_drop);
                dropout_apply_inplace(dk.data(), seq_len * td, cache->qkv_drop);
                dropout_apply_inplace(dv.data(), seq_len * td, cache->qkv_drop);
            }

            std::vector<float> gx((size_t)seq_len * td, 0.0f);
            for (int t = 0; t < seq_len; t++) {
                std::vector<float> aq(td, 0.0f), ak(td, 0.0f), av(td, 0.0f);
                q_proj.backward(&xp[t*td], &dq[t*td], aq.data(), lr);
                k_proj.backward(&xp[t*td], &dk[t*td], ak.data(), lr);
                v_proj.backward(&xp[t*td], &dv[t*td], av.data(), lr);
                for (int i = 0; i < td; i++) gx[t*td + i] = aq[i] + ak[i] + av[i];
            }
            kit.shift_backward(gx.data(), seq_len, lr);
            if (gi) {
                const float* kg = kit.grad();
                if (kg) for (int i = 0; i < seq_len * td; i++) gi[i] = kg[i];
                else std::fill(gi, gi + (size_t)seq_len * td, 0.0f);
            }
            return;
        }

        // Fallback: recompute (perilaku lama)
        const float* xp = kit.prepare(x, seq_len);
        std::vector<float> q, k, v; _proj(xp, seq_len, q, k, v);
        apply_rope(q, k, seq_len, head_dim, num_heads, td);
        std::vector<float> q_rope = q, k_rope = k;
        _qk_norm_fwd(q, k, seq_len);

        std::vector<float> ao((size_t)seq_len * td, 0.0f);
        for (int h = 0; h < num_heads; h++)
            for (int i = 0; i < seq_len; i++)
                for (int d = 0; d < head_dim; d++) {
                    float val = 0;
                    for (int j = 0; j <= i; j++)
                        val += aw_in[h*seq_len*seq_len + i*seq_len + j] * v[j*td + h*head_dim + d];
                    ao[i*td + h*head_dim + d] = val;
                }

        std::vector<float> gated((size_t)seq_len * td, 0.0f);
        kit.gate_apply(ao.data(), gated.data(), seq_len);

        std::vector<float> g_gated((size_t)seq_len * td, 0.0f);
        for (int t = 0; t < seq_len; t++)
            out_proj.backward(&gated[t*td], &go[t*td], &g_gated[t*td], lr);

        std::vector<float> gao((size_t)seq_len * td, 0.0f);
        kit.begin_backward(seq_len);
        kit.gate_backward(ao.data(), g_gated.data(), gao.data(), seq_len, lr);

        std::vector<float> dq((size_t)seq_len * td, 0.0f),
                           dk((size_t)seq_len * td, 0.0f),
                           dv((size_t)seq_len * td, 0.0f);
        float invsd = 1.0f / std::sqrt((float)head_dim);
        kit.backward_scores(q.data(), k.data(), v.data(), aw_in.data(), gao.data(),
                            seq_len, invsd, dq.data(), dk.data(), dv.data());
        kit.finish_decay_sink(seq_len, lr);

        _qk_norm_bwd(q_rope, k_rope, dq, dk, seq_len, lr);
        _rope_inv(dq, seq_len);
        _rope_inv(dk, seq_len);

        std::vector<float> gx((size_t)seq_len * td, 0.0f);
        for (int t = 0; t < seq_len; t++) {
            std::vector<float> aq(td, 0.0f), ak(td, 0.0f), av(td, 0.0f);
            q_proj.backward(&xp[t*td], &dq[t*td], aq.data(), lr);
            k_proj.backward(&xp[t*td], &dk[t*td], ak.data(), lr);
            v_proj.backward(&xp[t*td], &dv[t*td], av.data(), lr);
            for (int i = 0; i < td; i++) gx[t*td + i] = aq[i] + ak[i] + av[i];
        }
        kit.shift_backward(gx.data(), seq_len, lr);
        if (gi) {
            const float* kg = kit.grad();
            if (kg) for (int i = 0; i < seq_len * td; i++) gi[i] = kg[i];
            else {
                std::fill(gi, gi + (size_t)seq_len * td, 0.0f);
                SPOK_GUARD_MSG("MHA.backward", "kit.grad() null -> gi=0");
            }
        }
    }

    void apply_update(float lr) {
        q_proj.apply_update(lr);
        k_proj.apply_update(lr);
        v_proj.apply_update(lr);
        out_proj.apply_update(lr);
        kit.apply_update(lr);   // [FIX] propagate to kit params

        b1t_qk *= ADAM_BETA1; b2t_qk *= ADAM_BETA2;
        float bc1 = std::max(1.0f - b1t_qk, BC_FLOOR);
        float bc2 = std::max(1.0f - b2t_qk, BC_FLOOR);
        for (int i = 0; i < dim; i++) {
            if (grad_ok(g_qn[i])) {
                m_qn[i] = ADAM_BETA1 * m_qn[i] + (1 - ADAM_BETA1) * g_qn[i];
                v_qn[i] = ADAM_BETA2 * v_qn[i] + (1 - ADAM_BETA2) * g_qn[i] * g_qn[i];
                float mh_q = m_qn[i] / bc1, vh_q = v_qn[i] / bc2;
                float upd_q = clampf(mh_q / (std::sqrt(vh_q) + ADAM_EPS) + WEIGHT_DECAY * qn_gamma[i],
                                     -MOMENTUM_CLIP, MOMENTUM_CLIP);
                qn_gamma[i] = clampf(qn_gamma[i] - lr * upd_q, GAMMA_MIN, GAMMA_MAX);
            }
            if (grad_ok(g_kn[i])) {
                m_kn[i] = ADAM_BETA1 * m_kn[i] + (1 - ADAM_BETA1) * g_kn[i];
                v_kn[i] = ADAM_BETA2 * v_kn[i] + (1 - ADAM_BETA2) * g_kn[i] * g_kn[i];
                float mh_k = m_kn[i] / bc1, vh_k = v_kn[i] / bc2;
                float upd_k = clampf(mh_k / (std::sqrt(vh_k) + ADAM_EPS) + WEIGHT_DECAY * kn_gamma[i],
                                     -MOMENTUM_CLIP, MOMENTUM_CLIP);
                kn_gamma[i] = clampf(kn_gamma[i] - lr * upd_k, GAMMA_MIN, GAMMA_MAX);
            }
            g_qn[i] = 0.0f; g_kn[i] = 0.0f;
        }
    }

    // [FIX] Propagate to kit
    void set_accumulate_mode(bool m) {
        kit.set_accumulate_mode(m);
    }
};