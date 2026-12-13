// =========================================================
// TRANSFORMER MODEL (guarded) — P0 + P1 cache
// =========================================================
struct TrainingCache {
    std::vector<std::vector<float>> bi;
    std::vector<float> fn;
    std::vector<std::vector<float>> saved_aw;
    std::vector<BlockActivations> block_caches;
    std::vector<float> raw_logits;    // (L * V) pre-cap, untuk LogitGuard backward
    DropoutMask embed_drop;           // [DROPOUT] embedding dropout (model-level)
    uint32_t dropout_seed = 0;   // [DROPOUT] set by sequence_loss per call
    int seq_len = 0;
    bool valid = false;
    void clear() {
        valid = false; seq_len = 0;
        embed_drop.clear();
        for (auto& b : block_caches) b.clear();
    }
};

struct TransformerModel {
    std::vector<float> embed, m_embed, v_embed;
    std::vector<float> g_embed;
    float emb_b1t = 1.0f, emb_b2t = 1.0f;
    std::vector<float> pos_embed, m_pos_embed, v_pos_embed;
    std::vector<float> g_pos_embed;
    float pos_emb_b1t = 1.0f, pos_emb_b2t = 1.0f;
    std::vector<TransformerBlock> blocks;
    RMSNorm final_ln; Linear lm_head;
    Linear role_head;
    int vocab_size = 0, dim = 0, num_blocks = 0;

    void init(int nv, int d, int nb, int heads, int fd, std::mt19937& rng) {
        vocab_size = std::max(0, nv); dim = std::max(0, d); num_blocks = std::max(0, nb);
        if (dim <= 0 || num_blocks <= 0 || vocab_size <= 0) {
            SPOK_GUARD_MSG("Model.init", "invalid dim/blocks/vocab — model tidak siap");
        }
        std::normal_distribution<float> nd(0.0f, 0.02f);
        embed.assign((size_t)vocab_size * dim, 0.0f); for (auto& v : embed) v = nd(rng);
        m_embed.assign(embed.size(), 0.0f); v_embed.assign(embed.size(), 0.0f);
        g_embed.assign(embed.size(), 0.0f);
        emb_b1t = 1.0f; emb_b2t = 1.0f;
        pos_embed.assign((size_t)MAXLEN * dim, 0.0f);
        for (auto& pv : pos_embed) pv = nd(rng);
        m_pos_embed.assign(pos_embed.size(), 0.0f);
        v_pos_embed.assign(pos_embed.size(), 0.0f);
        g_pos_embed.assign(pos_embed.size(), 0.0f);
        pos_emb_b1t = 1.0f; pos_emb_b2t = 1.0f;
        blocks.resize(num_blocks);
        for (int i = 0; i < num_blocks; i++) blocks[i].init(dim, heads, fd, rng);
        final_ln.init(dim); lm_head.init(dim, vocab_size, rng);
        role_head.init(dim, NCLASSES, rng);
    }

    inline int safe_id(int id) const {
        if (vocab_size <= 0) return 0;
        if (id < 0) return 0;
        if (id >= vocab_size) return vocab_size - 1;
        return id;
    }

    void forward(const int* ids, int seq_len, float* logits,
                 std::vector<std::vector<float>>& aaw, float* role_logits = nullptr,
                 TrainingCache* cache = nullptr) const {
        SPOK_REQUIRE(ids != nullptr && logits != nullptr && seq_len > 0 &&
                     dim > 0 && vocab_size > 0, "Model.forward", "null/dim/seq guard");
        if (seq_len > MAXLEN) seq_len = MAXLEN;
        if (seq_len <= 0) return;
        int ts = seq_len * dim;

        std::vector<float> x(ts);
        for (int t = 0; t < seq_len; t++) {
            int sid = safe_id(ids[t]);
            std::copy(&embed[(size_t)sid*dim], &embed[(size_t)sid*dim] + dim, &x[t*dim]);
            int pos = std::min(t, std::max(0, MAXLEN - 1));
            const float* pe = &pos_embed[(size_t)pos*dim];
            for (int d2 = 0; d2 < dim; d2++) x[t*dim + d2] += pe[d2];
        }

        if (cache) {
            cache->bi.resize(num_blocks + 1);
            cache->block_caches.resize(num_blocks);
            cache->saved_aw.resize(num_blocks);
            cache->raw_logits.assign((size_t)seq_len * vocab_size, 0.0f);
            // [DROPOUT] generate all masks per block
            if (DROPOUT_ENABLE && DROPOUT_RATE > 0.0f && DROPOUT_RATE < 1.0f) {
                int ts = seq_len * dim;
                dropout_make_mask(cache->embed_drop, ts, DROPOUT_RATE,
                                  cache->dropout_seed ^ 0xABCDEF01u);
                for (int b = 0; b < num_blocks; b++) {
                    auto& bc = cache->block_caches[b];
                    uint32_t s = cache->dropout_seed + (uint32_t)b * 0x9E3779B9u;
                    dropout_make_mask(bc.attn_drop, ts, DROPOUT_RATE, s);
                    dropout_make_mask(bc.ffn_drop,  ts, DROPOUT_RATE, s ^ 0xDEADBEEFu);
                    dropout_make_mask(bc.attn.qkv_drop, ts, DROPOUT_RATE, s ^ 0x11111111u);
                    int fd_cur = MOE_ENABLE ? blocks[b].moe_ffn.get_fd()
                                            : blocks[b].ffn.fc1.out_dim;
                    int K_cur  = MOE_ENABLE ? blocks[b].moe_ffn.top_k : 1;
                    if (fd_cur > 0)
                        dropout_make_mask(bc.ffn.post_drop, seq_len * K_cur * fd_cur,
                                          DROPOUT_RATE, s ^ 0x33333333u);
                }
            }
            // [DROPOUT] apply embedding dropout ke x SEBELUM simpan bi[0]
            if (cache->embed_drop.valid) {
                dropout_apply_inplace(x.data(), seq_len * dim, cache->embed_drop);
            }
            cache->bi[0] = x;
        }

        aaw.resize(num_blocks);
        std::vector<float> bo(ts);
        for (int b = 0; b < num_blocks; b++) {
            BlockActivations* bc = cache ? &cache->block_caches[b] : nullptr;
            blocks[b].forward(x.data(), seq_len, bo.data(), aaw[b], bc);
            if (cache) cache->bi[b + 1] = bo;
            x.swap(bo);  // [OPT] pointer swap; tidak deep-copy ts floats per block
        }

        std::vector<float> fn(ts);
        for (int t = 0; t < seq_len; t++) final_ln.forward(&x[t*dim], &fn[t*dim]);

        // LM head + LogitGuard; cache raw logits jika diminta (P1 #2)
        for (int t = 0; t < seq_len; t++) {
            if (cache) {
                lm_head.forward(&fn[t*dim], &cache->raw_logits[(size_t)t*vocab_size]);
                std::copy(&cache->raw_logits[(size_t)t*vocab_size],
                          &cache->raw_logits[(size_t)t*vocab_size] + vocab_size,
                          &logits[(size_t)t*vocab_size]);
                modern::LogitGuard::forward(&logits[(size_t)t*vocab_size], vocab_size);
            } else {
                lm_head.forward(&fn[t*dim], &logits[(size_t)t*vocab_size]);
                modern::LogitGuard::forward(&logits[(size_t)t*vocab_size], vocab_size);
            }
        }
        if (role_logits)
            for (int t = 0; t < seq_len; t++)
                role_head.forward(&fn[t*dim], &role_logits[t*NCLASSES]);

        if (cache) {
            cache->fn = fn;
            cache->saved_aw = aaw;
            cache->seq_len = seq_len;
            cache->valid = true;
        }
    }

    void backward(const int* ids, int seq_len, const float* dl, float lr,
                  const float* drole = nullptr,
                  const TrainingCache* cache = nullptr) {
        SPOK_REQUIRE(ids != nullptr && dl != nullptr && seq_len > 0 &&
                     dim > 0 && vocab_size > 0, "Model.backward", "null/dim/seq guard");
        if (seq_len > MAXLEN) seq_len = MAXLEN;
        int ts = seq_len * dim;

        bool cached = cache && cache->valid && cache->seq_len == seq_len
                      && (int)cache->bi.size() == num_blocks + 1
                      && (int)cache->fn.size() == ts;

        std::vector<float> x_buf, fn_buf;
        std::vector<std::vector<float>> bi_buf, saved_aw_buf;

        if (!cached) {
            x_buf.resize(ts);
            for (int t = 0; t < seq_len; t++) {
                int sid = safe_id(ids[t]);
                std::copy(&embed[(size_t)sid*dim], &embed[(size_t)sid*dim] + dim, &x_buf[t*dim]);
                int pos = std::min(t, std::max(0, MAXLEN - 1));
                const float* pe = &pos_embed[(size_t)pos*dim];
                for (int d2 = 0; d2 < dim; d2++) x_buf[t*dim + d2] += pe[d2];
            }
            bi_buf.resize(num_blocks + 1); bi_buf[0] = x_buf;
            saved_aw_buf.resize(num_blocks);
            for (int b = 0; b < num_blocks; b++) {
                std::vector<float> bo(ts);
                blocks[b].forward(bi_buf[b].data(), seq_len, bo.data(), saved_aw_buf[b]);
                bi_buf[b + 1] = bo;
            }
            fn_buf.resize(ts);
            for (int t = 0; t < seq_len; t++)
                final_ln.forward(&bi_buf[num_blocks][t*dim], &fn_buf[t*dim]);
        }

        const auto& bi = cached ? cache->bi : bi_buf;
        const auto& fn = cached ? cache->fn : fn_buf;
        const auto& saved_aw = cached ? cache->saved_aw : saved_aw_buf;

        // LogitGuard backward: pakai raw_logits cache jika tersedia (P1 #2)
        std::vector<float> cd(dl, dl + (size_t)seq_len * vocab_size);
        if (modern::LogitGuard::enabled()) {
            float invL = 1.0f / (float)seq_len;
            bool raw_cached = cached
                && (int)cache->raw_logits.size() == seq_len * vocab_size;
            if (raw_cached) {
                for (int t = 0; t < seq_len; t++) {
                    modern::LogitGuard::backward_from_raw(
                        &cache->raw_logits[(size_t)t*vocab_size],
                        &cd[(size_t)t*vocab_size], vocab_size, invL);
                }
            } else {
                std::vector<float> raw(vocab_size);
                for (int t = 0; t < seq_len; t++) {
                    lm_head.forward(&fn[t*dim], raw.data());
                    modern::LogitGuard::backward_from_raw(raw.data(),
                        &cd[(size_t)t*vocab_size], vocab_size, invL);
                }
            }
        }

        std::vector<float> crole;
        if (drole) crole.assign(drole, drole + (size_t)seq_len * NCLASSES);

        float gn = 0;
        for (size_t i = 0; i < cd.size(); i++) gn += cd[i] * cd[i];
        for (size_t i = 0; i < crole.size(); i++) gn += crole[i] * crole[i];
        gn = std::sqrt(gn);
        float sc = (gn > GRAD_CLIP) ? GRAD_CLIP / gn : 1.0f;
        for (auto& v : cd) v *= sc;
        for (auto& v : crole) v *= sc;

        std::vector<float> gfn(ts, 0.0f);
        for (int t = 0; t < seq_len; t++)
            lm_head.backward(&fn[t*dim], &cd[(size_t)t*vocab_size], &gfn[t*dim], lr);
        if (!crole.empty()) {
            for (int t = 0; t < seq_len; t++) {
                std::vector<float> gr(dim, 0.0f);
                role_head.backward(&fn[t*dim], &crole[(size_t)t*NCLASSES], gr.data(), lr);
                for (int i = 0; i < dim; i++) gfn[t*dim + i] += gr[i];
            }
        }
        std::vector<float> gbo(ts, 0.0f);
        for (int t = 0; t < seq_len; t++)
            final_ln.backward(&bi[num_blocks][t*dim], &gfn[t*dim], &gbo[t*dim], lr);

        std::vector<float> gc = gbo;
        for (int b = num_blocks - 1; b >= 0; b--) {
            std::vector<float> gp(ts, 0.0f);
            const BlockActivations* bc = cached ? &cache->block_caches[b] : nullptr;
            blocks[b].backward(bi[b].data(), seq_len, gc.data(), saved_aw[b],
                               gp.data(), lr, bc);
            gc = gp;
        }

        // [DROPOUT] reverse embedding dropout: ∂L/∂x_pre = mask * inv_keep * ∂L/∂x_post
        if (cached && cache->embed_drop.valid && cache->embed_drop.size == ts) {
            dropout_apply_inplace(gc.data(), ts, cache->embed_drop);
        }

        for (int t = 0; t < seq_len; t++) {
            int tid = safe_id(ids[t]);
            for (int d = 0; d < dim; d++) {
                float grad = gc[t*dim + d];
                if (grad_ok(grad)) g_embed[(size_t)tid*dim + d] += grad;
            }
        }
        for (int pt = 0; pt < seq_len; pt++) {
            int pos = std::min(pt, std::max(0, MAXLEN - 1));
            for (int pd = 0; pd < dim; pd++) {
                float pgrad = gc[pt*dim + pd];
                if (grad_ok(pgrad)) g_pos_embed[(size_t)pos*dim + pd] += pgrad;
            }
        }
    }

    void apply_update(float lr) {
        for (auto& B : blocks) B.apply_update(lr);
        final_ln.apply_update(lr);
        lm_head.apply_update(lr);
        role_head.apply_update(lr);

        emb_b1t *= ADAM_BETA1; emb_b2t *= ADAM_BETA2;
        float bc1 = std::max(1.0f - emb_b1t, BC_FLOOR);
        float bc2 = std::max(1.0f - emb_b2t, BC_FLOOR);
        for (size_t idx = 0; idx < embed.size(); idx++) {
            float grad = g_embed[idx];
            if (grad_ok(grad)) {
                m_embed[idx] = ADAM_BETA1 * m_embed[idx] + (1.0f - ADAM_BETA1) * grad;
                v_embed[idx] = ADAM_BETA2 * v_embed[idx] + (1.0f - ADAM_BETA2) * grad * grad;
                float mh = m_embed[idx] / bc1, vh = v_embed[idx] / bc2;
                float upd = clampf(mh / (std::sqrt(vh) + ADAM_EPS) + WEIGHT_DECAY * embed[idx],
                                   -MOMENTUM_CLIP, MOMENTUM_CLIP);
                embed[idx] = clampf(embed[idx] - lr * upd, -WEIGHT_CLIP, WEIGHT_CLIP);
            }
            g_embed[idx] = 0.0f;
        }

        pos_emb_b1t *= ADAM_BETA1; pos_emb_b2t *= ADAM_BETA2;
        float pbc1 = std::max(1.0f - pos_emb_b1t, BC_FLOOR);
        float pbc2 = std::max(1.0f - pos_emb_b2t, BC_FLOOR);
        for (size_t idx = 0; idx < pos_embed.size(); idx++) {
            float pgrad = g_pos_embed[idx];
            if (grad_ok(pgrad)) {
                m_pos_embed[idx] = ADAM_BETA1 * m_pos_embed[idx] + (1.0f - ADAM_BETA1) * pgrad;
                v_pos_embed[idx] = ADAM_BETA2 * v_pos_embed[idx] + (1.0f - ADAM_BETA2) * pgrad * pgrad;
                float pmh = m_pos_embed[idx] / pbc1, pvh = v_pos_embed[idx] / pbc2;
                float pupd = clampf(pmh / (std::sqrt(pvh) + ADAM_EPS) + WEIGHT_DECAY * pos_embed[idx],
                                    -MOMENTUM_CLIP, MOMENTUM_CLIP);
                pos_embed[idx] = clampf(pos_embed[idx] - lr * pupd, -WEIGHT_CLIP, WEIGHT_CLIP);
            }
            g_pos_embed[idx] = 0.0f;
        }
    }

    // params_healthy TIDAK BERUBAH dari versi Anda
    bool params_healthy() const {
        if (!finite_vector(embed)) return false;
        if (!finite_vector(m_embed)) return false;
        if (!finite_vector(v_embed)) return false;
        if (!finite_vector(pos_embed)) return false;
        if (!finite_vector(m_pos_embed)) return false;
        if (!finite_vector(v_pos_embed)) return false;
        if (!finite_vector(lm_head.w)) return false;
        if (!finite_vector(lm_head.bias)) return false;
        if (!finite_vector(lm_head.m_w)) return false;
        if (!finite_vector(lm_head.v_w)) return false;
        if (!finite_vector(lm_head.m_b)) return false;
        if (!finite_vector(lm_head.v_b)) return false;
        if (!finite_vector(role_head.w)) return false;
        if (!finite_vector(role_head.bias)) return false;
        if (!finite_vector(role_head.m_w)) return false;
        if (!finite_vector(role_head.v_w)) return false;
        if (!finite_vector(role_head.m_b)) return false;
        if (!finite_vector(role_head.v_b)) return false;
        if (!finite_vector(final_ln.gamma)) return false;
        if (!finite_vector(final_ln.m_gamma)) return false;
        if (!finite_vector(final_ln.v_gamma)) return false;
        for (auto& B : blocks) {
            if (!B.attn.kit.healthy()) return false;
            if (!finite_vector(B.ln1.gamma)) return false;
            if (!finite_vector(B.ln1.m_gamma)) return false;
            if (!finite_vector(B.ln1.v_gamma)) return false;
            if (!finite_vector(B.ln2.gamma)) return false;
            if (!finite_vector(B.ln2.m_gamma)) return false;
            if (!finite_vector(B.ln2.v_gamma)) return false;
            if (!finite_vector(B.attn.q_proj.w)) return false;
            if (!finite_vector(B.attn.q_proj.bias)) return false;
            if (!finite_vector(B.attn.q_proj.m_w)) return false;
            if (!finite_vector(B.attn.q_proj.v_w)) return false;
            if (!finite_vector(B.attn.k_proj.w)) return false;
            if (!finite_vector(B.attn.k_proj.bias)) return false;
            if (!finite_vector(B.attn.v_proj.w)) return false;
            if (!finite_vector(B.attn.v_proj.bias)) return false;
            if (!finite_vector(B.attn.out_proj.w)) return false;
            if (!finite_vector(B.attn.out_proj.bias)) return false;
            if (!finite_vector(B.attn.qn_gamma)) return false;
            if (!finite_vector(B.attn.kn_gamma)) return false;
            if (!finite_vector(B.attn.m_qn)) return false;
            if (!finite_vector(B.attn.v_qn)) return false;
            if (!finite_vector(B.attn.m_kn)) return false;
            if (!finite_vector(B.attn.v_kn)) return false;
            if (!finite_vector(B.ffn.fc1.w)) return false;
            if (!finite_vector(B.ffn.fc1.bias)) return false;
            if (!finite_vector(B.ffn.gate.w)) return false;
            if (!finite_vector(B.ffn.gate.bias)) return false;
            if (!finite_vector(B.ffn.fc2.w)) return false;
            if (!finite_vector(B.ffn.fc2.bias)) return false;
            // [MOE] check MoE params if enabled
            if (MOE_ENABLE && !B.moe_ffn.healthy()) return false;
            if (!finite_vector(B.attn_scale)) return false;
            if (!finite_vector(B.ffn_scale)) return false;
            if (!finite_vector(B.m_as)) return false;
            if (!finite_vector(B.v_as)) return false;
            if (!finite_vector(B.m_fs)) return false;
            if (!finite_vector(B.v_fs)) return false;
        }
        return true;
    }
};

static TransformerModel g_model;
static std::vector<std::vector<float>> g_last_aw;
static std::vector<int> g_last_roles;

// =========================================================
// [STATS] Hitung total parameter trainable (dense atau MoE).
// Aman dipanggil setelah g_model.init(). Sebelum init → 0.
// =========================================================
static size_t count_model_params() {
    size_t n = 0;
    n += g_model.embed.size();
    n += g_model.pos_embed.size();
    for (const auto& B : g_model.blocks) {
        n += B.ln1.gamma.size() + B.ln2.gamma.size();
        n += B.attn.q_proj.w.size()   + B.attn.q_proj.bias.size();
        n += B.attn.k_proj.w.size()   + B.attn.k_proj.bias.size();
        n += B.attn.v_proj.w.size()   + B.attn.v_proj.bias.size();
        n += B.attn.out_proj.w.size() + B.attn.out_proj.bias.size();
        n += B.attn.qn_gamma.size()   + B.attn.kn_gamma.size();
        // FFN: MoE vs dense
        if (MOE_ENABLE) {
            n += B.moe_ffn.router.w.size() + B.moe_ffn.router.bias.size();
            for (const auto& E : B.moe_ffn.experts) {
                n += E.fc1.w.size()  + E.fc1.bias.size();
                n += E.gate.w.size() + E.gate.bias.size();
                n += E.fc2.w.size()  + E.fc2.bias.size();
            }
        } else {
            n += B.ffn.fc1.w.size()  + B.ffn.fc1.bias.size();
            n += B.ffn.gate.w.size() + B.ffn.gate.bias.size();
            n += B.ffn.fc2.w.size()  + B.ffn.fc2.bias.size();
        }
        n += B.attn_scale.size() + B.ffn_scale.size();
        n += B.attn.kit.param_count();
    }
    n += g_model.final_ln.gamma.size();
    n += g_model.lm_head.w.size() + g_model.lm_head.bias.size();
    n += g_model.role_head.w.size() + g_model.role_head.bias.size();
    return n;
}