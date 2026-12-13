// =============================================================================
//  11.3  PROYEKSI KECIL MILIK PAKET (tidak menyentuh Linear host)
// =============================================================================
struct MLinear {
    int in = 0, out = 0;
    std::vector<float> w, b, mw, vw, mb, vb;
    std::vector<float> gw, gb;
    float b1t = 1.0f, b2t = 1.0f;
    bool accumulate_mode = false;   // [FIX] false = single-shot, true = batch

    void init(int i, int o, float wstd, std::mt19937& rng) {
        in = i; out = o;
        w.assign((size_t)i * o, 0.0f);
        if (wstd > 0.0f) {
            std::normal_distribution<float> nd(0.0f, wstd);
            for (size_t k = 0; k < w.size(); k++) w[k] = nd(rng);
        }
        b.assign((size_t)o, 0.0f);
        mw.assign(w.size(), 0.0f); vw.assign(w.size(), 0.0f);
        mb.assign((size_t)o, 0.0f); vb.assign((size_t)o, 0.0f);
        gw.assign(w.size(), 0.0f); gb.assign((size_t)o, 0.0f);
        b1t = 1.0f; b2t = 1.0f;
        accumulate_mode = false;
    }

    void forward(const float* x, float* y) const {
        for (int o = 0; o < out; o++) {
            float s = b[o];
            const float* wr = &w[(size_t)o * in];
            for (int i = 0; i < in; i++) s += wr[i] * x[i];
            y[o] = s;
        }
    }

    // [FIX] Akumulasi gradient saja. Tidak apply Adam (kecuali non-accumulate single-shot).
    void backward(const float* x, const float* gy, float* gx, float lr) {
        if (!accumulate_mode) { reset_accumulator(); }

        // (a) gradien input pakai bobot LAMA (K6)
        for (int o = 0; o < out; o++) {
            float g = gy[o];
            if (!mok(g)) continue;
            gb[o] += g;                              // AKUMULASI
            const float* wr = &w[(size_t)o * in];
            float* gr = &gw[(size_t)o * in];
            for (int i = 0; i < in; i++) {
                if (gx) gx[i] += g * wr[i];
                float grad = g * x[i];
                if (mok(grad)) gr[i] += grad;        // AKUMULASI
            }
        }

        // (b) single-shot: apply langsung, batch: nanti via apply_update
        if (!accumulate_mode) {
            if (lr > 0.0f) apply_internal(lr);
            reset_accumulator();
        }
    }

    // Apply Adam ke gradient yang sudah diakumulasi (untuk batch mode)
    void apply_update(float lr) {
        if (!accumulate_mode || lr <= 0.0f) return;
        apply_internal(lr);
        reset_accumulator();
    }

    void reset_accumulator() {
        std::fill(gw.begin(), gw.end(), 0.0f);
        std::fill(gb.begin(), gb.end(), 0.0f);
    }

    void apply_internal(float lr) {
        b1t *= ADAM_BETA1; b2t *= ADAM_BETA2;
        float bc1 = std::max(1.0f - b1t, MBC);
        float bc2 = std::max(1.0f - b2t, MBC);
        adam_tensor(w.data(), mw.data(), vw.data(), gw.data(), (int)w.size(),
                    bc1, bc2, lr, MODERN_WD, -MODERN_WEIGHT_CLIP, MODERN_WEIGHT_CLIP);
        adam_tensor(b.data(), mb.data(), vb.data(), gb.data(), out,
                    bc1, bc2, lr, 0.0f, -MODERN_WEIGHT_CLIP, MODERN_WEIGHT_CLIP);
    }

    bool healthy() const {
        return mfinite_vec(w) && mfinite_vec(b) &&
               mfinite_vec(mw) && mfinite_vec(vw) &&
               mfinite_vec(mb) && mfinite_vec(vb);
    }
};
