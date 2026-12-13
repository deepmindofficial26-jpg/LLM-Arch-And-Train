// =============================================================================
//  11.2  M6 — CAUTIOUS ADAM-atan2-W (decoupled)
// =============================================================================
//  Catatan kontrak:
//   • lr <= 0  → return tanpa mutasi apa pun (I6, dipakai selftest).
//   • gx tidak disentuh di sini; fungsi ini hanya meng-update parameter.
//   • wd dikenakan pada SEMUA elemen tensor yang dipanggil. Karena itu bias
//     dipanggil terpisah dengan wd = 0.
static void adam_tensor(float* p, float* m, float* v, const float* g, int n,
                        float bc1, float bc2, float lr, float wd,
                        float pmin, float pmax)
{
    if (lr <= 0.0f || n <= 0) return;                 // I6

    // Buffer langkah di stack-heap kecil; n maksimum = dim*dim = 4096.
    std::vector<float> u((size_t)n, 0.0f);
    int nvalid = 0, nmask = 0;

    for (int i = 0; i < n; i++) {
        float gg = g[i];
        if (!mok(gg)) { u[i] = 0.0f; continue; }

        m[i] = ADAM_BETA1 * m[i] + (1.0f - ADAM_BETA1) * gg;
        v[i] = ADAM_BETA2 * v[i] + (1.0f - ADAM_BETA2) * gg * gg;

        if (!std::isfinite(m[i]) || !std::isfinite(v[i])) {
            m[i] = 0.0f; v[i] = 0.0f; u[i] = 0.0f; continue;   // I5
        }

        float mh = m[i] / bc1;
        float vh = v[i] / bc2;
        if (vh < 0.0f) vh = 0.0f;

        // atan2: tanpa eps, scale-invariant, terbounded ±π (M6).
        float ui = MODERN_ATAN2_SCALE * std::atan2(mh, std::sqrt(vh));
        ui = mclamp(ui, -MODERN_UPDATE_CLIP, MODERN_UPDATE_CLIP);
        u[i] = ui;
        nvalid++;
        if (!MODERN_CAUTIOUS || ui * gg > 0.0f) nmask++;
    }

    float rescale = 1.0f;
    if (MODERN_CAUTIOUS && nmask > 0 && nvalid > 0)
        rescale = (float)nvalid / (float)nmask;

    for (int i = 0; i < n; i++) {
        float step = 0.0f;
        if (mok(g[i])) {
            bool keep = (!MODERN_CAUTIOUS) || (u[i] * g[i] > 0.0f);
            if (keep) step = u[i] * rescale;
        }
        float np = p[i] - lr * step - lr * wd * p[i];   // WD DECOUPLED
        if (!std::isfinite(np)) np = p[i];
        p[i] = mclamp(np, pmin, pmax);
    }
}

