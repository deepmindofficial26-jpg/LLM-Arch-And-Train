namespace modern {

// =============================================================================
//  11.1  PRIMITIF NUMERIK
// =============================================================================
static constexpr float MBC = 1e-12f;   // floor bias-correction (selaras BC_FLOOR host)

static inline float mclamp(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Skrining gradien: selaras grad_ok() host, tapi di namespace sendiri (K7).
static inline bool mok(float g) {
    return std::isfinite(g) && std::fabs(g) < 1e30f;
}

// Sigmoid stabil bercabang (tidak pernah exp dari argumen positif besar).
static inline float msigmoid(float x) {
    if (x >= 0.0f) { float z = std::exp(-x); return 1.0f / (1.0f + z); }
    float z = std::exp(x);
    return z / (1.0f + z);
}

// log(sigmoid(x)) stabil — inti dari FoX (M3).
static inline float mlogsig(float x) {
    if (x >= 0.0f) return -std::log1p(std::exp(-x));
    return x - std::log1p(std::exp(x));
}

static inline float mlogit(float p) {
    float pc = mclamp(p, 1e-6f, 1.0f - 1e-6f);
    return std::log(pc / (1.0f - pc));
}

static inline float msoftcap(float x, float c) { return c * std::tanh(x / c); }

static inline float msoftcap_d(float x, float c) {
    float t = std::tanh(x / c);
    return 1.0f - t * t;
}

static inline bool mfinite_vec(const std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); i++) if (!std::isfinite(v[i])) return false;
    return true;
}

