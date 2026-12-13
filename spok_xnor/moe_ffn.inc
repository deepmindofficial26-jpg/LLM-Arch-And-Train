// =========================================================
// moe_ffn.inc — MoE FFN (Top-1 Router + N SwiGLU Experts) + FFNActivations
// =========================================================
// Requires (include order in spok_xnor.cpp):
//   1. spok_config.h     — MOE_* constants
//   2. dropout.inc       — DropoutMask
//   3. feed_forward.inc  — FeedForward
//   4. moe_ffn.inc       — THIS FILE (defines FFNActivations + MoEFFN)
//   5. transformer_block.inc — uses FFNActivations + MoEFFN
// =========================================================

// =========================================================
// FFNActivations — shared FFN cache struct (dense & MoE)
// Definisi tunggal. JANGAN dideklarasikan ulang di file lain.
// =========================================================
struct FFNActivations {
    std::vector<float> h1;      // (L * K * fd) pre-activation fc1  (K=1 dense)
    std::vector<float> g1;      // (L * K * fd) gate output
    std::vector<float> post;    // (L * K * fd) silu(h1) * g1 (post-dropout)
    DropoutMask post_drop;      // [DROPOUT] mask FFN internal (L * K * fd)

    // [MOE] Extra cache (empty in dense mode). K = top_k (K=1 for dense).
    std::vector<int>   selected_expert;   // (L * K)      — expert indices per token
    std::vector<float> router_logits;     // (L * N)      — raw router logits
    std::vector<float> router_probs;      // (L * N)      — softmax probs
    std::vector<float> gate_weights;      // (L * K)      — gate values per token
    std::vector<float> expert_out;        // (L * K * dim) — pre-gate expert output
    std::vector<float> lb_f;              // (N)          — per-expert fraction
    int seq_len = 0;
    bool valid = false;
    void clear() {
        valid = false; seq_len = 0; post_drop.clear();
        selected_expert.clear(); router_logits.clear();
        router_probs.clear(); gate_weights.clear();
        expert_out.clear(); lb_f.clear();
    }
};

// =========================================================
// MoEFFN — Top-K Router + N SwiGLU Experts
// =========================================================
// Formula per token (top-1):
//   r = W_router @ x + b_router              (n_experts logits)
//   s = softmax(r)                            (full softmax)
//   e* = argmax(s)
//   g = s[e*]                                 (softmax prob, <1)
//   y = g * Expert_{e*}(x)                    (SwiGLU output)
//
// Backward (softmax full + zero-out):
//   dL/dy_e = g * dL/dy
//   dL/dg   = <dL/dy, Expert_{e*}(x)>
//   dL/ds_j = (j==e*) ? dL/dg : 0
//   dsum    = Σ_j s_j * dL/ds_j = s[e*] * dL/dg
//   dL/dr_i = s_i * (dL/ds_i - dsum)
//   + LB loss gradient
// =========================================================
struct MoEFFN {
    int dim = 0, ffn_dim = 0, n_experts = 0, top_k = 1;
    bool enabled = false;

    Linear router;                       // d -> n_experts
    std::vector<FeedForward> experts;    // N instance FeedForward (dense each)

    // ------- init -------
    void init(int d, int fd, std::mt19937& rng) {
        if (!MOE_ENABLE) { enabled = false; return; }
        dim = std::max(0, d); ffn_dim = std::max(0, fd);
        n_experts = std::max(2, MOE_EXPERTS);
        top_k = std::max(1, std::min(MOE_TOP_K, n_experts));
        if (dim <= 0 || ffn_dim <= 0) {
            SPOK_GUARD_MSG("MoEFFN.init", "invalid dim/fd — MoE disabled");
            enabled = false; return;
        }
        router.init(dim, n_experts, rng);
        {
            float scale = MOE_ROUTER_INIT_STD * std::sqrt((float)dim);
            for (auto& w : router.w) w *= scale;
        }
        experts.resize(n_experts);
        for (int e = 0; e < n_experts; e++) {
            std::mt19937 expert_rng(rng());
            experts[e].init(dim, ffn_dim, expert_rng);
        }
        enabled = true;
    }

    int get_fd() const { return experts.empty() ? 0 : experts[0].fc1.out_dim; }

    // ------- forward (cached, training) -------
    void forward_cached(const float* x, int seq_len, float* out,
                        FFNActivations& cache,
                        const DropoutMask* post_drop_opt = nullptr) const {
        SPOK_REQUIRE(enabled && x && out && seq_len > 0 && dim > 0 && ffn_dim > 0,
                     "MoEFFN.forward_cached", "not enabled or bad args");
        int fd = ffn_dim;
        int N = n_experts;
        int K = top_k;   // [TOP-K] 1 for top-1, >1 for multi-expert routing

        cache.h1.assign((size_t)seq_len * K * fd, 0.0f);
        cache.g1.assign((size_t)seq_len * K * fd, 0.0f);
        cache.post.assign((size_t)seq_len * K * fd, 0.0f);
        cache.expert_out.assign((size_t)seq_len * K * dim, 0.0f);
        cache.selected_expert.assign((size_t)seq_len * K, 0);
        cache.router_logits.assign((size_t)seq_len * N, 0.0f);
        cache.router_probs.assign((size_t)seq_len * N, 0.0f);
        cache.gate_weights.assign((size_t)seq_len * K, 0.0f);
        cache.lb_f.assign(N, 0.0f);
        cache.post_drop = (post_drop_opt) ? *post_drop_opt : DropoutMask();
        // Note: cache.post_drop copy is for backward lookup (via FFNActivations.post_drop)

        std::vector<float> r(N), s(N), h1_t(fd), g1_t(fd), post_t(fd), eout_t(dim);
        std::vector<int> order(N);
        bool drop_active = (post_drop_opt && post_drop_opt->valid &&
                            post_drop_opt->size == seq_len * K * fd);

        for (int t = 0; t < seq_len; t++) {
            const float* x_t = &x[(size_t)t * dim];
            router.forward(x_t, r.data());

            float mx = r[0];
            for (int i = 1; i < N; i++) mx = std::max(mx, r[i]);
            float sum = 0.0f;
            for (int i = 0; i < N; i++) { s[i] = std::exp(r[i] - mx); sum += s[i]; }
            float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;
            for (int i = 0; i < N; i++) s[i] *= inv;

            for (int i = 0; i < N; i++) {
                cache.router_logits[(size_t)t * N + i] = r[i];
                cache.router_probs[(size_t)t * N + i] = s[i];
            }

            // [TOP-K] partial_sort untuk K expert teratas
            for (int i = 0; i < N; i++) order[i] = i;
            std::partial_sort(order.begin(), order.begin() + K, order.end(),
                              [&](int a, int b) { return s[a] > s[b]; });

            float* out_t = &out[(size_t)t * dim];
            for (int i = 0; i < dim; i++) out_t[i] = 0.0f;

            for (int k = 0; k < K; k++) {
                int e = order[k];
                float g = s[e];
                cache.selected_expert[(size_t)t * K + k] = e;
                cache.gate_weights[(size_t)t * K + k] = g;

                experts[e].fc1.forward(x_t, h1_t.data());
                experts[e].gate.forward(x_t, g1_t.data());
                for (int i = 0; i < fd; i++) {
                    float hv = h1_t[i], gv = g1_t[i];
                    post_t[i] = hv * stable_sigmoid(hv) * gv;
                    cache.h1[((size_t)t * K + k) * fd + i] = hv;
                    cache.g1[((size_t)t * K + k) * fd + i] = gv;
                }
                if (drop_active) {
                    const uint8_t* mask_k = &post_drop_opt->mask[((size_t)t * K + k) * fd];
                    float ik = post_drop_opt->inv_keep;
                    for (int i = 0; i < fd; i++) post_t[i] *= mask_k[i] * ik;
                }
                for (int i = 0; i < fd; i++)
                    cache.post[((size_t)t * K + k) * fd + i] = post_t[i];

                experts[e].fc2.forward(post_t.data(), eout_t.data());
                for (int i = 0; i < dim; i++) {
                    cache.expert_out[((size_t)t * K + k) * dim + i] = eout_t[i];
                    out_t[i] += g * eout_t[i];
                }
            }
        }

        // [TOP-K] lb_f = fraction of (token,k) selections per expert (sum=1)
        for (int t = 0; t < seq_len; t++)
            for (int k = 0; k < K; k++)
                cache.lb_f[cache.selected_expert[(size_t)t * K + k]] += 1.0f;
        for (int i = 0; i < N; i++) cache.lb_f[i] /= (float)(seq_len * K);

        cache.seq_len = seq_len;
        cache.valid = true;
    }

    // ------- forward (no cache, inference) -------
    void forward_no_cache(const float* x, int seq_len, float* out) const {
        SPOK_REQUIRE(enabled && x && out && seq_len > 0,
                     "MoEFFN.forward_no_cache", "not enabled or bad args");
        int N = n_experts;
        int fd = ffn_dim;
        int K = top_k;
        std::vector<float> r(N), s(N), h1_t(fd), g1_t(fd), post_t(fd);
        std::vector<int> order(N);
        for (int t = 0; t < seq_len; t++) {
            const float* x_t = &x[(size_t)t * dim];
            router.forward(x_t, r.data());
            float mx = r[0];
            for (int i = 1; i < N; i++) mx = std::max(mx, r[i]);
            float sum = 0.0f;
            for (int i = 0; i < N; i++) { s[i] = std::exp(r[i] - mx); sum += s[i]; }
            float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;
            for (int i = 0; i < N; i++) s[i] *= inv;

            for (int i = 0; i < N; i++) order[i] = i;
            std::partial_sort(order.begin(), order.begin() + K, order.end(),
                              [&](int a, int b) { return s[a] > s[b]; });

            float* out_t = &out[(size_t)t * dim];
            for (int i = 0; i < dim; i++) out_t[i] = 0.0f;
            std::vector<float> expert_out(dim);
            for (int k = 0; k < K; k++) {
                int e = order[k];
                float g = s[e];
                experts[e].fc1.forward(x_t, h1_t.data());
                experts[e].gate.forward(x_t, g1_t.data());
                for (int i = 0; i < fd; i++) {
                    float hv = h1_t[i], gv = g1_t[i];
                    post_t[i] = hv * stable_sigmoid(hv) * gv;
                }
                experts[e].fc2.forward(post_t.data(), expert_out.data());
                for (int i = 0; i < dim; i++)
                    out_t[i] += g * expert_out[i];
            }
        }
    }

    // ------- backward (NOT const — mutates optimizer accumulators) -------
    void backward(const float* x, int seq_len, const float* g_fo_per_token,
                  float* gi, float lr,
                  const FFNActivations& cache) {
        SPOK_REQUIRE(enabled && x && g_fo_per_token && gi && seq_len > 0 &&
                     cache.valid && (int)cache.selected_expert.size() == seq_len * top_k,
                     "MoEFFN.backward", "not enabled or bad cache");
        int N = n_experts;
        int fd = ffn_dim;
        int K = top_k;
        bool drop_active = cache.post_drop.valid && cache.post_drop.size == seq_len * K * fd;

        std::vector<float> dr(N), ds(N);
        std::vector<float> dx_router(dim);
        std::vector<float> dx_expert(dim);
        std::vector<float> dx_expert_k(dim);
        std::vector<float> post_t(fd);
        std::vector<float> dexpert_out(dim);

        for (int t = 0; t < seq_len; t++) {
            const float* x_t = &x[(size_t)t * dim];
            const float* g_fo_t = &g_fo_per_token[(size_t)t * dim];
            const float* s = &cache.router_probs[(size_t)t * N];

            for (int i = 0; i < N; i++) ds[i] = 0.0f;
            for (int i = 0; i < dim; i++) dx_expert[i] = 0.0f;

            // [TOP-K] setiap expert terpilih menyumbang dg_k = <g_fo, expert_out_k>
            for (int k = 0; k < K; k++) {
                int e = cache.selected_expert[(size_t)t * K + k];
                float g = cache.gate_weights[(size_t)t * K + k];
                const float* y_e = &cache.expert_out[((size_t)t * K + k) * dim];

                float dg = 0.0f;
                for (int i = 0; i < dim; i++) dg += g_fo_t[i] * y_e[i];
                ds[e] += dg;

                for (int i = 0; i < dim; i++) dexpert_out[i] = g * g_fo_t[i];

                std::fill(dx_expert_k.begin(), dx_expert_k.end(), 0.0f);
                std::copy(&cache.post[((size_t)t * K + k) * fd],
                          &cache.post[((size_t)t * K + k) * fd] + fd, post_t.begin());
                int post_offset = drop_active ? (int)(((size_t)t * K + k) * fd) : 0;
                experts[e].backward(x_t, post_t, dexpert_out.data(), dx_expert_k.data(), lr,
                                    &cache.h1[((size_t)t * K + k) * fd],
                                    &cache.g1[((size_t)t * K + k) * fd],
                                    drop_active ? &cache.post_drop : nullptr,
                                    post_offset);
                for (int i = 0; i < dim; i++) dx_expert[i] += dx_expert_k[i];
            }

            // softmax backward dengan dL/ds (hanya pada expert terpilih)
            float dsum = 0.0f;
            for (int i = 0; i < N; i++) dsum += s[i] * ds[i];
            for (int i = 0; i < N; i++) dr[i] = s[i] * (ds[i] - dsum);

            if (MOE_LOAD_BALANCE_WEIGHT > 0.0f &&
                (int)cache.lb_f.size() == N && seq_len > 0) {
                float lb_dot = 0.0f;
                for (int j = 0; j < N; j++) lb_dot += cache.lb_f[j] * s[j];
                float lb_scale = MOE_LOAD_BALANCE_WEIGHT * (float)N / (float)seq_len;
                for (int i = 0; i < N; i++)
                    dr[i] += lb_scale * s[i] * (cache.lb_f[i] - lb_dot);
            }

            std::fill(dx_router.begin(), dx_router.end(), 0.0f);
            router.backward(x_t, dr.data(), dx_router.data(), lr);

            for (int i = 0; i < dim; i++)
                gi[(size_t)t * dim + i] = dx_router[i] + dx_expert[i];
        }
    }

    void apply_update(float lr) {
        if (!enabled) return;
        router.apply_update(lr);
        for (auto& e : experts) e.apply_update(lr);
    }

    bool healthy() const {
        if (!enabled) return true;
        if (!router.healthy()) return false;
        for (const auto& e : experts) if (!e.healthy()) return false;
        return true;
    }
};