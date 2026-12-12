// =========================================================
// RMSNorm (guarded) — FIX: gradient accumulation + apply_update
// =========================================================
struct RMSNorm {
    std::vector<float> gamma, m_gamma, v_gamma;
    std::vector<float> g_gamma;  // [FIX]
    int dim = 0;
    float b1t = 1.0f, b2t = 1.0f;

    void init(int d) {
        dim = std::max(0, d);
        gamma.assign(dim, 1.0f);
        m_gamma.assign(dim, 0.0f); v_gamma.assign(dim, 0.0f);
        g_gamma.assign(dim, 0.0f);
        b1t = 1.0f; b2t = 1.0f;
    }

    float compute_rms(const float* x) const {
        if (!x || dim <= 0) return RMSNORM_EPS;
        float s = 0.0f; for (int i = 0; i < dim; i++) s += x[i] * x[i];
        return std::sqrt(s / dim + RMSNORM_EPS);
    }

    void forward(const float* in, float* out) const {
        SPOK_REQUIRE(in != nullptr && out != nullptr && dim > 0,
                     "RMSNorm.forward", "null/dim guard");
        float rms = compute_rms(in);
        if (rms < RMSNORM_EPS) rms = RMSNORM_EPS;
        float inv = 1.0f / rms;
        for (int i = 0; i < dim; i++) out[i] = gamma[i] * in[i] * inv;
    }

    // [FIX] hanya akumulasi g_gamma
    void backward(const float* in, const float* go, float* gi, float lr) {
        (void)lr;
        SPOK_REQUIRE(in != nullptr && go != nullptr && gi != nullptr && dim > 0,
                     "RMSNorm.backward", "null/dim guard");
        float rms = compute_rms(in);
        if (rms < RMSNORM_EPS) rms = RMSNORM_EPS;
        float inv = 1.0f / rms; float inv3 = inv / (rms * rms);

        float dot = 0.0f;
        for (int i = 0; i < dim; i++) dot += go[i] * gamma[i] * in[i];
        for (int i = 0; i < dim; i++) {
            gi[i] = go[i] * gamma[i] * inv - (in[i] * inv3 * dot / dim);
            float gg = go[i] * in[i] * inv;
            if (grad_ok(gg)) g_gamma[i] += gg;
        }
    }

    // [FIX] apply Adam sekali per step
    void apply_update(float lr) {
        if (dim <= 0) return;
        b1t *= ADAM_BETA1; b2t *= ADAM_BETA2;
        float bc1 = std::max(1.0f - b1t, BC_FLOOR);
        float bc2 = std::max(1.0f - b2t, BC_FLOOR);
        for (int i = 0; i < dim; i++) {
            float gg = g_gamma[i];
            if (!grad_ok(gg)) { g_gamma[i] = 0.0f; continue; }
            m_gamma[i] = ADAM_BETA1 * m_gamma[i] + (1.0f - ADAM_BETA1) * gg;
            v_gamma[i] = ADAM_BETA2 * v_gamma[i] + (1.0f - ADAM_BETA2) * gg * gg;
            float mh = m_gamma[i] / bc1, vh = v_gamma[i] / bc2;
            float upd = clampf(mh / (std::sqrt(vh) + ADAM_EPS) + WEIGHT_DECAY * gamma[i],
                               -MOMENTUM_CLIP, MOMENTUM_CLIP);
            gamma[i] = clampf(gamma[i] - lr * upd, GAMMA_MIN, GAMMA_MAX);
            g_gamma[i] = 0.0f;
        }
    }
};
