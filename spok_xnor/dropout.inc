// =========================================================
// dropout.inc — Dropout infrastructure (dipakai di banyak layer)
// =========================================================
// Inverted dropout (scale on forward), deterministik via seed.
// Saat mask tidak valid (DROPOUT_ENABLE=false atau p<=0), no-op.
// Backward memakai mask yang SAMA dengan forward → gradient eksak.

struct DropoutMask {
    std::vector<uint8_t> mask;
    float inv_keep = 1.0f;
    int size = 0;
    bool valid = false;
    void clear() { valid = false; size = 0; mask.clear(); inv_keep = 1.0f; }
};

static void dropout_make_mask(DropoutMask& m, int n, float p, uint32_t seed) {
    if (p <= 0.0f || p >= 1.0f || n <= 0) { m.clear(); return; }
    m.mask.resize(n);
    m.inv_keep = 1.0f / (1.0f - p);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (int i = 0; i < n; i++) m.mask[i] = (u(rng) >= p) ? 1 : 0;
    m.size = n;
    m.valid = true;
}

// In-place: x = x * mask * inv_keep (dipakai forward DAN backward, sama)
static void dropout_apply_inplace(float* x, int n, const DropoutMask& m) {
    if (!m.valid || m.size != n) return;
    for (int i = 0; i < n; i++) x[i] *= m.mask[i] * m.inv_keep;
}

// Copy version
static void dropout_apply_copy(const float* x, float* y, int n, const DropoutMask& m) {
    if (!m.valid || m.size != n) { std::copy(x, x + n, y); return; }
    for (int i = 0; i < n; i++) y[i] = x[i] * m.mask[i] * m.inv_keep;
}

// Backward-compat wrappers (dipakai transformer_block.inc)
static void dropout_forward(const float* x, float* y, const DropoutMask& m) {
    dropout_apply_copy(x, y, m.size, m);
}
static void dropout_backward(const float* dy, float* dx, const DropoutMask& m) {
    // Inverted dropout: backward operasi = forward operasi (x * mask * inv_keep)
    dropout_apply_copy(dy, dx, m.size, m);
}