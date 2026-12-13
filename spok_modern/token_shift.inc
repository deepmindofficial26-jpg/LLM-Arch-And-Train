// =============================================================================
//  11.4  M7 — TOKEN-SHIFT (opsional)
// =============================================================================
struct TokenShift {
    int dim = 0;
    std::vector<float> th, mth, vth, mu, gth;
    float b1t = 1.0f, b2t = 1.0f;
    bool accumulate_mode = false;   // [FIX]

    void init(int d) {
        dim = d;
        th.assign((size_t)d, mlogit(MODERN_SHIFT_INIT));
        mth.assign((size_t)d, 0.0f);
        vth.assign((size_t)d, 0.0f);
        mu.assign((size_t)d, MODERN_SHIFT_INIT);
        gth.assign((size_t)d, 0.0f);
        b1t = 1.0f; b2t = 1.0f;
        accumulate_mode = false;
    }

    void refresh_mu() {
        for (int d = 0; d < dim; d++) mu[d] = msigmoid(th[d]);
    }

    void forward(const float* x, float* y, int L) {
        refresh_mu();
        for (int t = 0; t < L; t++) {
            const float* xt = &x[(size_t)t * dim];
            const float* xp = (t > 0) ? &x[(size_t)(t - 1) * dim] : nullptr;
            float* yt = &y[(size_t)t * dim];
            for (int d = 0; d < dim; d++) {
                float prev = xp ? xp[d] : 0.0f;
                yt[d] = mu[d] * xt[d] + (1.0f - mu[d]) * prev;
            }
        }
    }

    // [FIX] Akumulasi saja, apply terpisah
    void backward(const float* x, const float* gy, float* gx, int L, float lr) {
        if (!accumulate_mode) reset_accumulator();
        for (int t = 0; t < L; t++) {
            const float* xt = &x[(size_t)t * dim];
            const float* xp = (t > 0) ? &x[(size_t)(t - 1) * dim] : nullptr;
            const float* gt = &gy[(size_t)t * dim];
            for (int d = 0; d < dim; d++) {
                float prev = xp ? xp[d] : 0.0f;
                gth[d] += gt[d] * (xt[d] - prev);
                if (gx) {
                    gx[(size_t)t * dim + d] += mu[d] * gt[d];
                    if (t > 0) gx[(size_t)(t - 1) * dim + d] += (1.0f - mu[d]) * gt[d];
                }
            }
        }
        for (int d = 0; d < dim; d++) gth[d] *= mu[d] * (1.0f - mu[d]);

        if (!accumulate_mode) {
            if (lr > 0.0f) apply_internal(lr);
            reset_accumulator();
        }
    }

    void apply_update(float lr) {
        if (!accumulate_mode || lr <= 0.0f) return;
        apply_internal(lr);
        reset_accumulator();
    }

    void reset_accumulator() {
        std::fill(gth.begin(), gth.end(), 0.0f);
    }

    void apply_internal(float lr) {
        b1t *= ADAM_BETA1; b2t *= ADAM_BETA2;
        float bc1 = std::max(1.0f - b1t, MBC);
        float bc2 = std::max(1.0f - b2t, MBC);
        adam_tensor(th.data(), mth.data(), vth.data(), gth.data(), dim,
                    bc1, bc2, lr, 0.0f, -8.0f, 8.0f);
    }

    bool healthy() const {
        return mfinite_vec(th) && mfinite_vec(mth) && mfinite_vec(vth);
    }
};

