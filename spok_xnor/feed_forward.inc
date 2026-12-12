// =========================================================
// FEED-FORWARD (guarded) — P0/P1: cache-friendly, h1/g1 reuse
// =========================================================
struct FeedForward {
    Linear fc1, fc2, gate;

    void init(int d, int fd, std::mt19937& rng) {
        fc1.init(d, fd, rng);
        std::mt19937 gate_rng(rng());
        gate.init(d, fd, gate_rng);
        fc2.init_scaled(fd, d, rng, RESIDUAL_SCALE);
    }

    static inline float silu(float x) { return x * stable_sigmoid(x); }

    // Per-token forward (legacy API).
    void forward(const float* x, float* out, std::vector<float>& hid) const {
        SPOK_REQUIRE(x != nullptr && out != nullptr && !hid.empty(),
                     "FFN.forward", "null/empty guard");
        if (hid.size() != (size_t)fc1.out_dim) {
            SPOK_GUARD_MSG("FFN.forward", "hid.size != fc1.out_dim -> resize");
            hid.resize(fc1.out_dim);
        }
        std::vector<float> g(hid.size());
        fc1.forward(x, hid.data());
        gate.forward(x, g.data());
        for (size_t i = 0; i < hid.size(); i++) hid[i] = silu(hid[i]) * g[i];
        fc2.forward(hid.data(), out);
    }

    // [P1] Sequence forward yang mengisi h1/g1/post_act per-token.
    // Dipakai oleh TransformerBlock::forward saat cache diminta.
    void forward_cached(const float* x, int seq_len, float* out,
                        std::vector<float>& h1_all,
                        std::vector<float>& g1_all,
                        std::vector<float>& post_all,
                        const DropoutMask* post_drop_opt = nullptr) const {
        SPOK_REQUIRE(x != nullptr && out != nullptr && seq_len > 0 && fc1.out_dim > 0,
                     "FFN.forward_cached", "null/dim guard");
        int fd = fc1.out_dim;
        int in = fc1.in_dim;
        h1_all.resize((size_t)seq_len * fd);
        g1_all.resize((size_t)seq_len * fd);
        post_all.resize((size_t)seq_len * fd);
        std::vector<float> h1(fd), g1(fd);
        // (1) build post_all (pre-dropout)
        for (int t = 0; t < seq_len; t++) {
            fc1.forward(&x[t*in], h1.data());
            gate.forward(&x[t*in], g1.data());
            for (int i = 0; i < fd; i++) {
                float hv = h1[i], gv = g1[i];
                h1_all[(size_t)t*fd + i] = hv;
                g1_all[(size_t)t*fd + i] = gv;
                post_all[(size_t)t*fd + i] = silu(hv) * gv;
            }
        }
        // (2) [DROPOUT] apply post-activation dropout
        if (post_drop_opt && post_drop_opt->valid
            && post_drop_opt->size == seq_len * fd) {
            dropout_apply_inplace(post_all.data(), seq_len * fd, *post_drop_opt);
        }
        // (3) fc2 per token
        for (int t = 0; t < seq_len; t++)
            fc2.forward(&post_all[(size_t)t*fd], &out[t*fc2.out_dim]);
    }

    // [P1] Backward dengan optional h1/g1 cache (hindari fc1/gate recompute).
    // post_act tetap wajib (untuk fc2.backward).
    void backward(const float* x, const std::vector<float>& post_act,
                  const float* go, float* gi, float lr,
                  const float* h1_cache = nullptr,
                  const float* g1_cache = nullptr,
                  const DropoutMask* post_drop_opt = nullptr,
                  int post_drop_offset = 0) {
        SPOK_REQUIRE(x != nullptr && go != nullptr && gi != nullptr,
                     "FFN.backward", "null guard");
        if (post_act.size() != (size_t)fc1.out_dim) {
            SPOK_GUARD_MSG("FFN.backward", "post_act.size != fc1.out_dim -> skip");
            std::fill(gi, gi + fc1.in_dim, 0.0f);
            return;
        }
        std::vector<float> g_post_act(post_act.size());
        fc2.backward(post_act.data(), go, g_post_act.data(), lr);
        // [DROPOUT] reverse internal FFN dropout (mask slice per token)
        if (post_drop_opt && post_drop_opt->valid
            && post_drop_offset + (int)post_act.size() <= post_drop_opt->size) {
            for (size_t i = 0; i < post_act.size(); i++)
                g_post_act[i] *= post_drop_opt->mask[post_drop_offset + i]
                               * post_drop_opt->inv_keep;
        }

        std::vector<float> h1_local, g1_local;
        const float* h1 = h1_cache;
        const float* g1 = g1_cache;
        if (!h1 || !g1) {
            h1_local.resize(post_act.size());
            g1_local.resize(post_act.size());
            fc1.forward(x, h1_local.data());
            gate.forward(x, g1_local.data());
            h1 = h1_local.data();
            g1 = g1_local.data();
        }

        std::vector<float> g_h1(post_act.size()), g_g1(post_act.size());
        for (size_t i = 0; i < post_act.size(); i++) {
            float xv = h1[i];
            float sig = stable_sigmoid(xv);
            float silu_value = xv * sig;
            float silu_derivative = sig + xv * sig * (1.0f - sig);
            g_h1[i] = g_post_act[i] * silu_derivative * g1[i];
            g_g1[i] = g_post_act[i] * silu_value;
        }
        std::vector<float> ga(fc1.in_dim, 0.0f), gb(fc1.in_dim, 0.0f);
        fc1.backward(x, g_h1.data(), ga.data(), lr);
        gate.backward(x, g_g1.data(), gb.data(), lr);
        for (int i = 0; i < fc1.in_dim; i++) gi[i] = ga[i] + gb[i];
    }

    void apply_update(float lr) {
        fc1.apply_update(lr);
        gate.apply_update(lr);
        fc2.apply_update(lr);
    }

    // [MOE] Helper: check parameter health (for MoEFFN::healthy recursion)
    bool healthy() const {
        return fc1.healthy() && fc2.healthy() && gate.healthy();
    }
};