// =========================================================
// C API
// =========================================================
extern "C" {

EXPORT void spok_init() {
    auto t_start = std::chrono::steady_clock::now();
    auto print_stage = [&](const char* name) {
        auto t = std::chrono::steady_clock::now();
        int sec = (int)std::chrono::duration_cast<std::chrono::seconds>(t - t_start).count();
        printf("[TIMING] %s: +%ds (total %ds)\n", name, sec, sec);
    };

    g_sentences = read_dataset_folder();
    print_stage("read_dataset_folder");
    if (g_ctrl_c_pressed) {
        printf("[SIGINT] abort setelah read_dataset_folder — tidak lanjut\n");
        return;
    }

    if (!g_sentences.empty()) {
        g_folder_mode = true;
        if (g_tokenizer.load(VOCAB_PATH)) {
            printf("[DATA] Loaded existing BPE vocab from %s\n", VOCAB_PATH);
        } else {
            printf("[DATA] No valid BPE vocab — training new (subsample %d, target %d)\n",
                   BPE_TRAIN_SAMPLES, BPE_TARGET_VOCAB);
            g_tokenizer.build_from_sentences(g_sentences);
            print_stage("BPE training");
            if (g_ctrl_c_pressed) {
                printf("[SIGINT] abort setelah BPE training — partial vocab TIDAK disimpan\n");
                return;
            }
            g_tokenizer.save(VOCAB_PATH);
            printf("[DATA] BPE vocab saved to %s\n", VOCAB_PATH);
        }
        build_dataset_from_sentences(g_sentences);
        print_stage("build_dataset_from_sentences");
        if (g_ctrl_c_pressed) {
            printf("[SIGINT] abort setelah build dataset\n");
            return;
        }
        printf("[DATA] Folder: %zu kalimat | %d sampel | vocab=%zu\n",
               g_sentences.size(), dataset_size(), g_tokenizer.id2bytes.size());
        std::vector<std::vector<std::string>>().swap(g_sentences);
    } else {
        g_folder_mode = false;
        if (!g_tokenizer.load(VOCAB_PATH)) {
            g_tokenizer.build_from_corpus();
            g_tokenizer.save(VOCAB_PATH);
        }
        build_dataset_fallback();
        printf("[DATA] Fallback: %d kalimat | vocab=%zu\n",
               dataset_size(), g_tokenizer.id2bytes.size());
    }

    std::mt19937 rng(42);
    g_model.init((int)g_tokenizer.id2bytes.size(), DIM, N_BLOCKS, GQA_HEADS, FFN_DIM, rng);
    print_stage("model init");
}
EXPORT int spok_build_vocab() {
    g_sentences = read_dataset_folder();
    if (!g_sentences.empty()) {
        g_folder_mode = true;
        g_tokenizer.build_from_sentences(g_sentences);
        build_dataset_from_sentences(g_sentences);
        std::vector<std::vector<std::string>>().swap(g_sentences);
    } else {
        g_folder_mode = false;
        g_tokenizer.build_from_corpus();
        build_dataset_fallback();
    }
    return g_tokenizer.save(VOCAB_PATH) ? 0 : -1;
}

EXPORT int spok_vocab_size() { return (int)g_tokenizer.id2word.size(); }
EXPORT const char* spok_vocab(int idx) { g_vocab_buf = g_tokenizer.decode(idx); return g_vocab_buf.c_str(); }
EXPORT int spok_maxlen()   { return MAXLEN; }
EXPORT int spok_nclasses() { return NCLASSES; }
EXPORT int spok_hidden()   { return DIM; }   // [FIX] hidden dim aktual = DIM, bukan HIDDEN legacy
EXPORT int spok_nlayers()  { return N_BLOCKS; }
EXPORT int spok_eos_id()   { return eos_id(); }
EXPORT int spok_dataset_size() { return dataset_size(); }

EXPORT int spok_modern_enabled() { return MODERN_ENABLE ? 1 : 0; }
EXPORT int spok_modern_params()  { return (int)modern::params_total(DIM, GQA_HEADS, N_BLOCKS); }
EXPORT int spok_modern_selftest(int verbose) { return modern::selftest(verbose != 0) ? 1 : 0; }
EXPORT int spok_total_params()   { return (int)count_model_params(); }
EXPORT int spok_moe_enabled()    { return MOE_ENABLE ? 1 : 0; }
EXPORT int spok_moe_experts()    { return MOE_ENABLE ? MOE_EXPERTS : 0; }

// [MSP2-3] Runtime sampling control — override penuh
EXPORT void spok_set_sampling(float top_p, int sample_mode) {
    g_sampling.top_p       = (top_p <= 0.0f || top_p > 1.0f) ? (float)GEN_TOP_P : top_p;
    g_sampling.sample_mode = (sample_mode != 0) ? 1 : 0;
}
// Extended setter (opsional, untuk tuning runtime)
EXPORT void spok_set_sampling_full(float top_p, int sample_mode, int top_k,
                                   float temperature, float rep_penalty,
                                   int max_new_tokens, int min_new_tokens,
                                   float min_confidence) {
    g_sampling.top_p              = (top_p > 0.0f && top_p <= 1.0f) ? top_p : (float)GEN_TOP_P;
    g_sampling.sample_mode        = (sample_mode != 0) ? 1 : 0;
    g_sampling.top_k              = (top_k > 0) ? top_k : (int)GEN_TOP_K;
    g_sampling.temperature        = (temperature > 0.0f) ? temperature : (float)GEN_TEMPERATURE;
    g_sampling.repetition_penalty = (rep_penalty > 1.0f) ? rep_penalty : (float)GEN_REPETITION_PENALTY;
    g_sampling.max_new_tokens     = (max_new_tokens > 0) ? max_new_tokens : (int)GEN_MAX_NEW_TOKENS;
    g_sampling.min_new_tokens     = (min_new_tokens >= 0) ? min_new_tokens : (int)GEN_MIN_NEW_TOKENS;
    g_sampling.min_confidence     = (min_confidence >= 0.0f) ? min_confidence : (float)GEN_MIN_CONFIDENCE;
}
EXPORT float spok_get_top_p()       { return g_sampling.top_p; }
EXPORT int   spok_get_sample_mode() { return g_sampling.sample_mode; }
EXPORT int   spok_get_top_k()       { return g_sampling.top_k; }
EXPORT float spok_get_temperature() { return g_sampling.temperature; }
EXPORT int spok_tokenize(const char* text, int* out_ids, int max_len) {
    if (!text || !out_ids || max_len <= 0) return 0;
    std::vector<int> ids = g_tokenizer.tokenize(text);
    int n = std::min((int)ids.size(), max_len);
    for (int i = 0; i < n; i++) out_ids[i] = ids[i];
    for (int i = n; i < max_len; i++) out_ids[i] = 0;
    return n;
}

// [VERIFICATION] spok_predict — safe, objective confidence gate.
// Behavior:
//   ENABLE_VERIFICATION=false  → return raw best (legacy behavior)
//   ENABLE_VERIFICATION=true:
//     conf >= CONFIDENCE_THRESHOLD  → return best, out_next_word = best
//     conf <  CONFIDENCE_THRESHOLD  → out_next_word = -1 (rejected marker),
//                                     return conf (caller decides what to do)
// NOTE: "topic mixing" is NOT checked — only objective confidence.
EXPORT float spok_predict(const int* ids, int seq_len, int* out_next_word) {
    if (!ids || seq_len <= 0 || g_model.vocab_size <= 0) {
        if (out_next_word) *out_next_word = 0;
        return 0.0f;
    }
    if (seq_len > MAXLEN) seq_len = MAXLEN;
    std::vector<float> logits((size_t)seq_len * g_model.vocab_size);
    std::vector<float> role_logits((size_t)seq_len * NCLASSES);
    std::vector<std::vector<float>> aaw;
    g_model.forward(ids, seq_len, logits.data(), aaw, role_logits.data());
    g_last_aw = aaw;
    g_last_roles.assign(seq_len, 0);
    for (int t = 0; t < seq_len; t++) {
        const float* rr = &role_logits[(size_t)t * NCLASSES];
        int bc = 0; float bv = rr[0];
        for (int c = 1; c < NCLASSES; c++) if (rr[c] > bv) { bv = rr[c]; bc = c; }
        g_last_roles[t] = bc;
    }
    int lp = seq_len - 1, best = 0;
    float bs = logits[(size_t)lp * g_model.vocab_size];
    for (int v = 1; v < g_model.vocab_size; v++)
        if (logits[(size_t)lp * g_model.vocab_size + v] > bs) { bs = logits[(size_t)lp * g_model.vocab_size + v]; best = v; }
    float mx = bs;
    for (int v = 0; v < g_model.vocab_size; v++) mx = std::max(mx, logits[(size_t)lp * g_model.vocab_size + v]);
    float sum = 0;
    for (int v = 0; v < g_model.vocab_size; v++) sum += std::exp(logits[(size_t)lp * g_model.vocab_size + v] - mx);
    if (sum <= 0 || !std::isfinite(sum)) {
        if (out_next_word) *out_next_word = 0;
        return 0.0f;
    }
    float conf = std::exp(bs - mx) / sum;

    // [VERIFICATION] Objective confidence gate
    if (ENABLE_VERIFICATION && conf < CONFIDENCE_THRESHOLD) {
        if (out_next_word) *out_next_word = -1;  // -1 = rejected
        return conf;
    }
    if (out_next_word) *out_next_word = best;
    return conf;
}

// [VERIFICATION] C API baru — expose status ke dashboard
EXPORT int   spok_verify_enabled()    { return ENABLE_VERIFICATION ? 1 : 0; }
EXPORT float spok_confidence_threshold() { return CONFIDENCE_THRESHOLD; }


EXPORT int spok_last_roles(int* out, int max_len) {
    if (!out || max_len <= 0) return 0;
    int n = std::min((int)g_last_roles.size(), max_len);
    for (int i = 0; i < n; i++) out[i] = g_last_roles[i];
    return n;
}

