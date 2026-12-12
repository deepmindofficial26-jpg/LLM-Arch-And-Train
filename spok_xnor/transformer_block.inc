// =========================================================
// TRANSFORMER BLOCK (guarded) — P0 cache + P1 FFN cache + DROPOUT prep
// =========================================================
// (DropoutMask & helpers dipindah ke dropout.inc, included sebelum file ini)
// [MOE-FIX] FFNActivations sekarang didefinisikan di feed_forward.inc
// (dipindah karena MoEFFN membutuhkannya sebelum transformer_block.inc).
// Definisi duplikat dihapus untuk menghindari redefinition error.

struct BlockActivations {
    std::vector<float> n1, ao, res, n2, fo;
    MHAActivations attn;
    FFNActivations ffn;
    DropoutMask attn_drop;   // [DROPOUT] after attn_scale * ao
    DropoutMask ffn_drop;    // [DROPOUT] after ffn_scale * fo
    int seq_len = 0;
    bool valid = false;
    void clear() {
        valid = false; seq_len = 0;
        attn.clear();
        ffn.clear();
        attn_drop.clear();
        ffn_drop.clear();
    }
};

struct TransformerBlock {
    RMSNorm ln1, ln2;
    MultiHeadAttention attn;
    FeedForward ffn;         // dense (active if MOE_ENABLE=false)
    MoEFFN moe_ffn;          // MoE  (active if MOE_ENABLE=true)
    int dim = 0;
    std::vector<float> attn_scale, ffn_scale;
    std::vector<float> m_as, v_as, m_fs, v_fs;
    std::vector<float> g_as, g_fs;
    float b1t_ls = 1.0f, b2t_ls = 1.0f;

    void init(int d, int heads, int fd, std::mt19937& rng) {
        dim = std::max(0, d);
        ln1.init(dim); ln2.init(dim);
        attn.init(dim, heads, rng);
        if (MOE_ENABLE) {
            moe_ffn.init(dim, fd, rng);
            // ffn stays default (empty vectors) — not used
        } else {
            ffn.init(dim, fd, rng);
        }
        attn_scale.assign(dim, LAYERSCALE_INIT);
        ffn_scale.assign(dim, LAYERSCALE_INIT);
        m_as.assign(dim, 0.0f); v_as.assign(dim, 0.0f);
        m_fs.assign(dim, 0.0f); v_fs.assign(dim, 0.0f);
        g_as.assign(dim, 0.0f); g_fs.assign(dim, 0.0f);
        b1t_ls = 1.0f; b2t_ls = 1.0f;
    }

    void forward(const float* x, int seq_len, float* out, std::vector<float>& aw,
                 BlockActivations* cache = nullptr) const {
        SPOK_REQUIRE(x != nullptr && out != nullptr && seq_len > 0 && dim > 0,
                     "Block.forward", "null/seq/dim guard");
        if (seq_len > MAXLEN) seq_len = MAXLEN;
        int ts = seq_len * dim;
        std::vector<float> n1(ts), ao(ts), res(ts), n2(ts), fo(ts);

        for (int t = 0; t < seq_len; t++) ln1.forward(&x[t*dim], &n1[t*dim]);
        attn.forward(n1.data(), seq_len, ao.data(), aw, cache ? &cache->attn : nullptr);
        // [DROPOUT] attn path: scale -> maybe dropout -> residual add
        std::vector<float> scaled_ao(ts);
        for (int i = 0; i < ts; i++) scaled_ao[i] = attn_scale[i%dim] * ao[i];
        if (cache && cache->attn_drop.valid && (int)cache->attn_drop.mask.size() == ts)
            dropout_forward(scaled_ao.data(), scaled_ao.data(), cache->attn_drop);
        for (int i = 0; i < ts; i++) res[i] = x[i] + scaled_ao[i];
        for (int t = 0; t < seq_len; t++) ln2.forward(&res[t*dim], &n2[t*dim]);

        // FFN: MoE vs dense, cached vs non-cached
        if (MOE_ENABLE) {
            if (cache) {
                moe_ffn.forward_cached(n2.data(), seq_len, fo.data(),
                                       cache->ffn, &cache->ffn.post_drop);
                cache->ffn.seq_len = seq_len;
                cache->ffn.valid = true;
            } else {
                moe_ffn.forward_no_cache(n2.data(), seq_len, fo.data());
            }
        } else {
            if (cache) {
                ffn.forward_cached(n2.data(), seq_len, fo.data(),
                                   cache->ffn.h1, cache->ffn.g1, cache->ffn.post,
                                   &cache->ffn.post_drop);
                cache->ffn.seq_len = seq_len;
                cache->ffn.valid = true;
            } else {
                std::vector<float> hid(std::max(1, ffn.fc1.out_dim));
                for (int t = 0; t < seq_len; t++) ffn.forward(&n2[t*dim], &fo[t*dim], hid);
            }
        }

        // [DROPOUT] ffn path: scale -> maybe dropout -> residual add
        std::vector<float> scaled_fo(ts);
        for (int i = 0; i < ts; i++) scaled_fo[i] = ffn_scale[i%dim] * fo[i];
        if (cache && cache->ffn_drop.valid && (int)cache->ffn_drop.mask.size() == ts)
            dropout_forward(scaled_fo.data(), scaled_fo.data(), cache->ffn_drop);
        for (int i = 0; i < ts; i++) out[i] = res[i] + scaled_fo[i];

        if (cache) {
            cache->n1 = n1; cache->ao = ao; cache->res = res;
            cache->n2 = n2; cache->fo = fo;
            cache->seq_len = seq_len;
            cache->valid = true;
        }
    }

    void backward(const float* x, int seq_len, const float* go,
                  const std::vector<float>& aw, float* gi, float lr,
                  const BlockActivations* cache = nullptr) {
        SPOK_REQUIRE(x != nullptr && go != nullptr && gi != nullptr &&
                     seq_len > 0 && dim > 0, "Block.backward", "null/seq/dim guard");
        if (seq_len > MAXLEN) seq_len = MAXLEN;
        int ts = seq_len * dim;

        bool cached = cache && cache->valid && cache->seq_len == seq_len
                      && (int)cache->n1.size() == ts;

        // Per-token FFN post_act — FIX bug lama (post_act terakhir dipakai untuk semua token)
        std::vector<float> n1_buf, ao_buf, res_buf, n2_buf, fo_buf;
        std::vector<std::vector<float>> hid_buf;  // per-token, benar
        int fd = ffn.fc1.out_dim;

        if (!cached) {
            n1_buf.resize(ts); ao_buf.resize(ts); res_buf.resize(ts);
            n2_buf.resize(ts); fo_buf.resize(ts);

            for (int t = 0; t < seq_len; t++) ln1.forward(&x[t*dim], &n1_buf[t*dim]);
            { std::vector<float> aw_dummy;
              attn.forward(n1_buf.data(), seq_len, ao_buf.data(), aw_dummy); }
            for (int i = 0; i < ts; i++) res_buf[i] = x[i] + attn_scale[i%dim] * ao_buf[i];
            for (int t = 0; t < seq_len; t++) ln2.forward(&res_buf[t*dim], &n2_buf[t*dim]);

            // [MOE-FIX] Branch on MOE_ENABLE for forward recompute
            if (MOE_ENABLE) {
                // Recompute MoE forward (dense ffn not initialized in MoE mode)
                moe_ffn.forward_no_cache(n2_buf.data(), seq_len, fo_buf.data());
            } else {
                hid_buf.resize(seq_len);
                for (int t = 0; t < seq_len; t++) hid_buf[t].resize(fd);
                for (int t = 0; t < seq_len; t++)
                    ffn.forward(&n2_buf[t*dim], &fo_buf[t*dim], hid_buf[t]);
            }
        }
        const std::vector<float>& n1  = cached ? cache->n1  : n1_buf;
        const std::vector<float>& ao  = cached ? cache->ao  : ao_buf;
        const std::vector<float>& res = cached ? cache->res : res_buf;
        const std::vector<float>& n2  = cached ? cache->n2  : n2_buf;
        const std::vector<float>& fo  = cached ? cache->fo  : fo_buf;

        // [DROPOUT] out = res + dropout(ffn_scale * fo)
        std::vector<float> g_scaled_fo(ts, 0.0f);
        bool ffn_drop_active = cached && cache->ffn_drop.valid
                               && (int)cache->ffn_drop.mask.size() == ts;
        if (ffn_drop_active) dropout_backward(go, g_scaled_fo.data(), cache->ffn_drop);
        else std::copy(go, go + ts, g_scaled_fo.begin());

        std::vector<float> g_res(ts, 0.0f), g_fo(ts, 0.0f);
        for (int i = 0; i < ts; i++) {
            g_res[i] = go[i];
            g_fo[i]  = g_scaled_fo[i] * ffn_scale[i % dim];
            g_fs[i % dim] += g_scaled_fo[i] * fo[i];
        }

        // FFN backward
        std::vector<float> g_n2(ts, 0.0f);
        if (MOE_ENABLE) {
            if (cached && cache->ffn.valid && cache->ffn.seq_len == seq_len) {
                moe_ffn.backward(n2.data(), seq_len, g_fo.data(),
                                 g_n2.data(), lr, cache->ffn);
            } else {
                // Fallback recompute (no cache) — MoE path without cache
                // Build minimal cache via forward_no_cache-like call
                SPOK_GUARD_MSG("Block.backward", "MoE backward without cache — skipping FFN");
                std::fill(g_n2.begin(), g_n2.end(), 0.0f);
            }
        } else {
            for (int t = 0; t < seq_len; t++) {
                if (cached && cache->ffn.valid && cache->ffn.seq_len == seq_len
                    && (int)cache->ffn.post.size() == (size_t)seq_len * fd) {
                    std::vector<float> post_t(&cache->ffn.post[(size_t)t*fd],
                                              &cache->ffn.post[(size_t)t*fd] + fd);
                    ffn.backward(&n2[t*dim], post_t, &g_fo[t*dim], &g_n2[t*dim], lr,
                                 &cache->ffn.h1[(size_t)t*fd],
                                 &cache->ffn.g1[(size_t)t*fd],
                                 &cache->ffn.post_drop, t * fd);
                } else {
                    ffn.backward(&n2[t*dim], hid_buf[t], &g_fo[t*dim], &g_n2[t*dim], lr);
                }
            }
        }

        // ln2
        std::vector<float> g_res2(ts, 0.0f);
        for (int t = 0; t < seq_len; t++)
            ln2.backward(&res[t*dim], &g_n2[t*dim], &g_res2[t*dim], lr);
        for (int i = 0; i < ts; i++) g_res[i] += g_res2[i];

        // res = x + attn_scale * ao
        std::vector<float> g_x(ts, 0.0f), g_ao(ts, 0.0f);
        for (int i = 0; i < ts; i++) {
            g_x[i]  = g_res[i];
            g_ao[i] = g_res[i] * attn_scale[i % dim];
            g_as[i % dim] += g_res[i] * ao[i];
        }

        // attn backward
        std::vector<float> g_n1(ts, 0.0f);
        attn.backward(n1.data(), aw, g_ao.data(), seq_len, g_n1.data(), lr,
                      cached ? &cache->attn : nullptr);

        // ln1
        std::vector<float> g_x2(ts, 0.0f);
        for (int t = 0; t < seq_len; t++)
            ln1.backward(&x[t*dim], &g_n1[t*dim], &g_x2[t*dim], lr);
        for (int i = 0; i < ts; i++) g_x[i] += g_x2[i];

        for (int i = 0; i < ts; i++) gi[i] = g_x[i];
    }

    void apply_update(float lr) {
        ln1.apply_update(lr);
        ln2.apply_update(lr);
        attn.apply_update(lr);
        if (MOE_ENABLE) moe_ffn.apply_update(lr);
        else            ffn.apply_update(lr);

        b1t_ls *= ADAM_BETA1; b2t_ls *= ADAM_BETA2;
        float bc1 = std::max(1.0f - b1t_ls, BC_FLOOR);
        float bc2 = std::max(1.0f - b2t_ls, BC_FLOOR);
        for (int i = 0; i < dim; i++) {
            float ga = g_as[i];
            if (grad_ok(ga)) {
                m_as[i] = ADAM_BETA1 * m_as[i] + (1 - ADAM_BETA1) * ga;
                v_as[i] = ADAM_BETA2 * v_as[i] + (1 - ADAM_BETA2) * ga * ga;
                float mh = m_as[i] / bc1, vh = v_as[i] / bc2;
                float upd = clampf(mh / (std::sqrt(vh) + ADAM_EPS) + WEIGHT_DECAY * attn_scale[i],
                                   -MOMENTUM_CLIP, MOMENTUM_CLIP);
                attn_scale[i] = clampf(attn_scale[i] - lr * upd, GAMMA_MIN, GAMMA_MAX);
            }
            float gf = g_fs[i];
            if (grad_ok(gf)) {
                m_fs[i] = ADAM_BETA1 * m_fs[i] + (1 - ADAM_BETA1) * gf;
                v_fs[i] = ADAM_BETA2 * v_fs[i] + (1 - ADAM_BETA2) * gf * gf;
                float mh = m_fs[i] / bc1, vh = v_fs[i] / bc2;
                float upd = clampf(mh / (std::sqrt(vh) + ADAM_EPS) + WEIGHT_DECAY * ffn_scale[i],
                                   -MOMENTUM_CLIP, MOMENTUM_CLIP);
                ffn_scale[i] = clampf(ffn_scale[i] - lr * upd, GAMMA_MIN, GAMMA_MAX);
            }
            g_as[i] = 0.0f; g_fs[i] = 0.0f;
        }
    }
};