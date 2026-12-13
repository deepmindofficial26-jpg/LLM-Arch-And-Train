// =============================================================================
//  11.6  M5 — LOGIT GUARD (final soft-cap + z-loss)
// =============================================================================
//  Stateless: tidak punya parameter, jadi TIDAK menambah apa pun ke file biner.
struct LogitGuard {

    static bool enabled() { return MODERN_ENABLE && MODERN_ENABLE_LOGITGUARD; }

    // Dipanggil tepat setelah lm_head.forward, in-place, untuk semua path
    // (training, evaluasi, prediksi, generasi) sehingga tidak ada train/infer gap.
    static void forward(float* logits, int n) {
        if (!enabled()) return;
        const float C = MODERN_FINAL_LOGIT_CAP;
        if (C <= 0.0f) return;
        for (int i = 0; i < n; i++) {
            float x = logits[i];
            if (!std::isfinite(x)) continue;
            logits[i] = C * std::tanh(x / C);
        }
    }

    // logsumexp stabil atas logit yang SUDAH dicap.
    static float logsumexp(const float* z, int n) {
        float mx = z[0];
        for (int i = 1; i < n; i++) if (z[i] > mx) mx = z[i];
        double s = 0.0;
        for (int i = 0; i < n; i++) s += std::exp((double)(z[i] - mx));
        if (s <= 0.0) return mx;
        return mx + (float)std::log(s);
    }

    // Kontribusi loss per posisi (caller membagi total dengan L, seperti v5.0).
    static float loss_add(const float* capped, int V) {
        if (!enabled() || MODERN_ZLOSS_WEIGHT <= 0.0f) return 0.0f;
        float lz = logsumexp(capped, V);
        if (!std::isfinite(lz)) return 0.0f;
        return MODERN_ZLOSS_WEIGHT * lz * lz;
    }

    // dl_row = gradien hulu terhadap logit TERCAP (sudah termasuk 1/L dari host).
    // raw    = logit SEBELUM cap (direkomputasi host dari fn yang sama).
    // invL   = 1/L, agar z-loss dirata-rata atas posisi persis seperti CE.
    //
    // PENTING: z-loss adalah fungsi logit tercap, jadi sukunya harus masuk
    // SEBELUM dikalikan cap'(raw). Urutan ini divalidasi oleh selftest T4.
    static void backward_from_raw(const float* raw, float* dl_row, int V, float invL) {
        if (!enabled()) return;
        const float C = MODERN_FINAL_LOGIT_CAP;

        float lz = 0.0f;
        bool do_z = (MODERN_ZLOSS_WEIGHT > 0.0f);

        if (C > 0.0f) {
            // hitung logit tercap untuk logsumexp & softmax
            // (V maksimum = ukuran vocab; buffer ini di luar loop inner-d, jadi wajar)
            std::vector<float> z((size_t)V);
            for (int v = 0; v < V; v++) {
                float r = raw[v];
                z[v] = std::isfinite(r) ? C * std::tanh(r / C) : 0.0f;
            }
            if (do_z) lz = logsumexp(z.data(), V);

            float mx = z[0];
            for (int v = 1; v < V; v++) if (z[v] > mx) mx = z[v];
            double sum = 0.0;
            for (int v = 0; v < V; v++) sum += std::exp((double)(z[v] - mx));
            float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;

            for (int v = 0; v < V; v++) {
                float r = raw[v];
                if (!std::isfinite(r)) { dl_row[v] = 0.0f; continue; }
                float t = std::tanh(r / C);
                float der = 1.0f - t * t;
                float p = std::exp(z[v] - mx) * inv;
                float up = dl_row[v];
                if (do_z) up += 2.0f * MODERN_ZLOSS_WEIGHT * lz * p * invL;
                dl_row[v] = up * der;
            }
        } else {
            if (!do_z) return;
            lz = logsumexp(raw, V);
            float mx = raw[0];
            for (int v = 1; v < V; v++) if (raw[v] > mx) mx = raw[v];
            double sum = 0.0;
            for (int v = 0; v < V; v++) sum += std::exp((double)(raw[v] - mx));
            float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
            for (int v = 0; v < V; v++) {
                float p = std::exp(raw[v] - mx) * inv;
                dl_row[v] += 2.0f * MODERN_ZLOSS_WEIGHT * lz * p * invL;
            }
        }
    }
};

