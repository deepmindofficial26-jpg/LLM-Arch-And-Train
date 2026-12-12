// =========================================================
// [MSP2-1/2/3] Runtime sampling config
// Nilai default SEMUA diambil dari spok_config.h.
// spok_set_sampling() boleh override saat runtime.
// =========================================================
struct SamplingConfig {
    float top_p              = GEN_TOP_P;
    int   sample_mode        = GEN_SAMPLE_MODE;
    int   top_k              = GEN_TOP_K;
    float temperature        = GEN_TEMPERATURE;
    float repetition_penalty = GEN_REPETITION_PENALTY;
    int   max_new_tokens     = GEN_MAX_NEW_TOKENS;
    int   min_new_tokens     = GEN_MIN_NEW_TOKENS;
    float min_confidence     = GEN_MIN_CONFIDENCE;
};
static SamplingConfig g_sampling;

// Helper akses
static inline float samp_top_p()          { return g_sampling.top_p; }
static inline int   samp_sample_mode()    { return g_sampling.sample_mode; }
static inline int   samp_top_k()          { return g_sampling.top_k; }
static inline float samp_temperature()    { return g_sampling.temperature; }
static inline float samp_rep_penalty()    { return g_sampling.repetition_penalty; }
static inline int   samp_max_new_tokens() { return g_sampling.max_new_tokens; }
static inline int   samp_min_new_tokens() { return g_sampling.min_new_tokens; }
static inline float samp_min_confidence() { return g_sampling.min_confidence; }

