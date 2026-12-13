// =========================================================
// LINEAR (guarded) — FIX: gradient accumulation + apply_update
// =========================================================
struct Linear {
    int in_dim = 0, out_dim = 0;
    std::vector<float> w, bias, m_w, v_w, m_b, v_b;
    // [FIX] accumulator gradien (bukan update langsung)
    std::vector<float> g_w, g_b;
    float b1t = 1.0f, b2t = 1.0f;

    void init(int in, int out, std::mt19937& rng) {
        in_dim = std::max(0, in); out_dim = std::max(0, out);
        if (in_dim == 0 || out_dim == 0) {
            w.clear(); bias.clear();
            m_w.clear(); v_w.clear(); m_b.clear(); v_b.clear();
            g_w.clear(); g_b.clear();
            return;
        }
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt((float)in_dim));
        w.resize((size_t)out_dim * in_dim); for (auto& v : w) v = nd(rng);
        bias.assign(out_dim, 0.0f);
        m_w.assign(w.size(), 0.0f); v_w.assign(w.size(), 0.0f);
        m_b.assign(out_dim, 0.0f); v_b.assign(out_dim, 0.0f);
        g_w.assign(w.size(), 0.0f); g_b.assign(out_dim, 0.0f);
        b1t = 1.0f; b2t = 1.0f;
    }

    void init_scaled(int in, int out, std::mt19937& rng, float sc) {
        init(in, out, rng);
        for (auto& v : w) v *= sc;
    }

    void forward(const float* x, float* out) const {
        SPOK_REQUIRE(x != nullptr && out != nullptr && in_dim > 0 && out_dim > 0,
                     "Linear.forward", "null/dim guard");
        if (w.size() != (size_t)out_dim * (size_t)in_dim) {
            SPOK_GUARD_MSG("Linear.forward", "w.size mismatch — zero output");
            for (int o = 0; o < out_dim; o++) out[o] = 0.0f;
            return;
        }
        #pragma omp parallel for schedule(static) if(out_dim > 64)
        for (int o = 0; o < out_dim; o++) {
            float s = bias[o]; const float* wr = &w[(size_t)o * in_dim];
            for (int i = 0; i < in_dim; i++) s += wr[i] * x[i];
            out[o] = s;
        }
    }

    // [FIX] Hanya mengakumulasi gradien parameter; tidak update bobot.
    void backward(const float* x, const float* go, float* gi, float lr) {
        (void)lr; // diabaikan, update dilakukan di apply_update()
        SPOK_REQUIRE(x != nullptr && go != nullptr && in_dim > 0 && out_dim > 0,
                     "Linear.backward", "null/dim guard");
        if (w.size() != (size_t)out_dim * (size_t)in_dim) {
            SPOK_GUARD_MSG("Linear.backward", "w.size mismatch — skip");
            return;
        }
        if (gi) std::fill(gi, gi + in_dim, 0.0f);

        #pragma omp parallel for schedule(static) if(out_dim > 64)
        for (int o = 0; o < out_dim; o++) {
            float g = go[o];
            if (!grad_ok(g)) continue;
            const float* wr = &w[(size_t)o * in_dim];
            float* gr = &g_w[(size_t)o * in_dim];
            for (int i = 0; i < in_dim; i++) {
                float grad = g * x[i];
                if (grad_ok(grad)) gr[i] += grad;
            }
            if (grad_ok(g)) g_b[o] += g;
        }

        // [OMP] Separate pass for gi — accumulated with lock-free atomic
        // (or leave serial if gi == nullptr, which is common for LM head).
        if (gi) {
            for (int o = 0; o < out_dim; o++) {
                float g = go[o];
                if (!grad_ok(g)) continue;
                const float* wr = &w[(size_t)o * in_dim];
                for (int i = 0; i < in_dim; i++) gi[i] += g * wr[i];
            }
        }
    }

    // [FIX] Apply Adam sekali per optimizer-step (setelah semua token diakumulasi).
    void apply_update(float lr) {
        if (in_dim <= 0 || out_dim <= 0) return;
        b1t *= ADAM_BETA1; b2t *= ADAM_BETA2;
        float bc1 = std::max(1.0f - b1t, BC_FLOOR);
        float bc2 = std::max(1.0f - b2t, BC_FLOOR);

        for (int o = 0; o < out_dim; o++) {
            float* wr = &w[(size_t)o * in_dim];
            float* mr = &m_w[(size_t)o * in_dim];
            float* vr = &v_w[(size_t)o * in_dim];
            float* gr = &g_w[(size_t)o * in_dim];
            for (int i = 0; i < in_dim; i++) {
                float grad = gr[i];
                if (!grad_ok(grad)) { gr[i] = 0.0f; continue; }
                mr[i] = ADAM_BETA1 * mr[i] + (1.0f - ADAM_BETA1) * grad;
                vr[i] = ADAM_BETA2 * vr[i] + (1.0f - ADAM_BETA2) * grad * grad;
                float mh = mr[i] / bc1, vh = vr[i] / bc2;
                float upd = clampf(mh / (std::sqrt(vh) + ADAM_EPS) + WEIGHT_DECAY * wr[i],
                                   -MOMENTUM_CLIP, MOMENTUM_CLIP);
                wr[i] = clampf(wr[i] - lr * upd, -WEIGHT_CLIP, WEIGHT_CLIP);
                gr[i] = 0.0f; // reset setelah apply
            }
            float gb = g_b[o];
            if (grad_ok(gb)) {
                m_b[o] = ADAM_BETA1 * m_b[o] + (1.0f - ADAM_BETA1) * gb;
                v_b[o] = ADAM_BETA2 * v_b[o] + (1.0f - ADAM_BETA2) * gb * gb;
                float mh = m_b[o] / bc1, vh = v_b[o] / bc2;
                float upd = clampf(mh / (std::sqrt(vh) + ADAM_EPS) + WEIGHT_DECAY * bias[o],
                                   -MOMENTUM_CLIP, MOMENTUM_CLIP);
                bias[o] = clampf(bias[o] - lr * upd, -WEIGHT_CLIP, WEIGHT_CLIP);
            }
            g_b[o] = 0.0f;
        }
    }
    bool healthy() const {
        return finite_vector(w) && finite_vector(bias) &&
               finite_vector(m_w) && finite_vector(v_w) &&
               finite_vector(m_b) && finite_vector(v_b);
    }
};