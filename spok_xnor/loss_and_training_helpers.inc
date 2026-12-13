// =========================================================
// Loss helpers — P0 cache di sequence_loss + train_one
// =========================================================
static uint64_t g_dropout_counter = 0;   // [DROPOUT] increment per training forward

static float sequence_loss(const Sample& s, std::vector<float>& logits_out,
                           std::vector<float>& role_out,
                           TrainingCache* cache = nullptr) {
    int L = s.prefix_len, V = g_model.vocab_size;
    if (L <= 0 || V <= 0) return INFINITY;
    logits_out.assign((size_t)L * V, 0.0f);
    role_out.assign((size_t)L * NCLASSES, 0.0f);

    if (cache) {
        cache->clear();
        cache->dropout_seed = (uint32_t)(g_dropout_counter++);
        g_model.forward(s.ids, L, logits_out.data(), cache->saved_aw,
                        role_out.data(), cache);
    } else {
        std::vector<std::vector<float>> aaw;
        g_model.forward(s.ids, L, logits_out.data(), aaw, role_out.data());
    }

    for (float v : logits_out) if (!std::isfinite(v)) return INFINITY;
    if (!role_out.empty()) for (float v : role_out) if (!std::isfinite(v)) return INFINITY;

    float loss = 0.0f;
    for (int t = 0; t < L; t++) {
        const float* row = &logits_out[(size_t)t * V];
        float mx = row[0];
        for (int v = 1; v < V; v++) mx = std::max(mx, row[v]);
        float sum = 0; std::vector<float> p(V);
        for (int v = 0; v < V; v++) { p[v] = std::exp(row[v] - mx); sum += p[v]; }
        if (sum <= 0 || !std::isfinite(sum)) return INFINITY;
        for (int v = 0; v < V; v++) p[v] /= sum;
        int tgt = (s.targets[t] >= 0 && s.targets[t] < V) ? s.targets[t] : 0;
        loss += -std::log(p[tgt] + 1e-9f);
        loss += modern::LogitGuard::loss_add(row, V);

        const float* rrow = &role_out[(size_t)t * NCLASSES];
        float rmx = rrow[0];
        for (int c = 1; c < NCLASSES; c++) rmx = std::max(rmx, rrow[c]);
        float rsum = 0; std::vector<float> q(NCLASSES);
        for (int c = 0; c < NCLASSES; c++) { q[c] = std::exp(rrow[c] - rmx); rsum += q[c]; }
        if (rsum <= 0 || !std::isfinite(rsum)) return INFINITY;
        for (int c = 0; c < NCLASSES; c++) q[c] /= rsum;
        int ltgt = (s.labels[t] >= 0 && s.labels[t] < NCLASSES) ? s.labels[t] : 0;
        loss += ROLE_LOSS_WEIGHT * -std::log(q[ltgt] + 1e-9f);
    }
    float base_loss = loss / L;

    // [MOE] Load balance loss (per-block, sekali per sample, bukan per token)
    if (MOE_ENABLE && MOE_LOAD_BALANCE_WEIGHT > 0.0f && cache) {
        int N = MOE_EXPERTS;
        for (int b = 0; b < g_model.num_blocks; b++) {
            const auto& ffn_c = cache->block_caches[b].ffn;
            if (!ffn_c.valid || (int)ffn_c.lb_f.size() != N) continue;
            int n_tok = ffn_c.seq_len;
            if (n_tok <= 0) continue;
            // P_i = mean router_probs over tokens
            std::vector<float> P(N, 0.0f);
            for (int t = 0; t < n_tok; t++)
                for (int i = 0; i < N; i++)
                    P[i] += ffn_c.router_probs[(size_t)t * N + i] / (float)n_tok;
            float lb = 0.0f;
            for (int i = 0; i < N; i++) lb += ffn_c.lb_f[i] * P[i];
            base_loss += MOE_LOAD_BALANCE_WEIGHT * (float)N * lb;
        }
    }
    return base_loss;
}

static float sequence_ce_only(const Sample& s, bool& ok) {
    ok = false;
    int L = s.prefix_len, V = g_model.vocab_size;
    if (L <= 0 || V <= 0) return 0.0f;
    std::vector<float> logits((size_t)L * V);
    std::vector<std::vector<float>> aaw;
    g_model.forward(s.ids, L, logits.data(), aaw);
    for (float v : logits) if (!std::isfinite(v)) return 0.0f;
    float ce = 0.0f;
    for (int t = 0; t < L; t++) {
        const float* row = &logits[(size_t)t * V];
        float mx = row[0];
        for (int v = 1; v < V; v++) mx = std::max(mx, row[v]);
        float sum = 0;
        for (int v = 0; v < V; v++) sum += std::exp(row[v] - mx);
        if (sum <= 0 || !std::isfinite(sum)) return 0.0f;
        int tgt = (s.targets[t] >= 0 && s.targets[t] < V) ? s.targets[t] : 0;
        float p = std::exp(row[tgt] - mx) / sum;
        ce += -std::log(p + 1e-9f);
    }
    ok = true;
    return ce / L;
}

// [P0/P1] train_one dengan activation cache — 1 forward, 1 backward, 1 apply_update.
// CATATAN MINI-BATCH: untuk batch > 1, panggil train_one() per sampel dulu,
// lalu panggil g_model.apply_update(lr) SEKALI setelah semua sampel selesai.
// Cache internal per-train_one, jadi batch tidak bocor antar sampel.
static void train_one(const Sample& s, float lr) {
    TrainingCache cache;
    std::vector<float> logits, role_logits;
    float loss = sequence_loss(s, logits, role_logits, &cache);
    if (!std::isfinite(loss)) return;
    int L = s.prefix_len, V = g_model.vocab_size;
    if (L <= 0 || V <= 0) return;
    float eps = LABEL_SMOOTHING;
    std::vector<float> dl(logits.size(), 0.0f), drole(role_logits.size(), 0.0f);
    for (int t = 0; t < L; t++) {
        const float* row = &logits[(size_t)t * V];
        float mx = row[0];
        for (int v = 1; v < V; v++) mx = std::max(mx, row[v]);
        float sum = 0; std::vector<float> p(V);
        for (int v = 0; v < V; v++) { p[v] = std::exp(row[v] - mx); sum += p[v]; }
        for (int v = 0; v < V; v++) p[v] /= sum;
        int tgt = (s.targets[t] >= 0 && s.targets[t] < V) ? s.targets[t] : 0;
        for (int v = 0; v < V; v++)
            dl[(size_t)t * V + v] = (p[v] - (v == tgt ? (1.0f - eps) : 0.0f) - eps / V) / L;

        const float* rrow = &role_logits[(size_t)t * NCLASSES];
        float rmx = rrow[0];
        for (int c = 1; c < NCLASSES; c++) rmx = std::max(rmx, rrow[c]);
        float rsum = 0; std::vector<float> q(NCLASSES);
        for (int c = 0; c < NCLASSES; c++) { q[c] = std::exp(rrow[c] - rmx); rsum += q[c]; }
        for (int c = 0; c < NCLASSES; c++) q[c] /= rsum;
        int ltgt = (s.labels[t] >= 0 && s.labels[t] < NCLASSES) ? s.labels[t] : 0;
        for (int c = 0; c < NCLASSES; c++)
            drole[(size_t)t * NCLASSES + c] = ROLE_LOSS_WEIGHT * (q[c] - (c == ltgt ? 1.0f : 0.0f)) / L;
    }
    // [MOE] accumulate expert usage statistics (for anomaly detection)
    if (MOE_ENABLE) moe_accumulate_expert_usage(cache);

    g_model.backward(s.ids, L, dl.data(), lr, drole.data(), &cache);
    g_model.apply_update(lr);
}

static int sample_correct(const Sample& s, int& total) {
    int L = s.prefix_len, V = g_model.vocab_size;
    total = L;
    if (L <= 0 || V <= 0) return 0;
    std::vector<float> logits((size_t)L * V);
    std::vector<std::vector<float>> aaw;
    g_model.forward(s.ids, L, logits.data(), aaw);
    int ok = 0;
    for (int t = 0; t < L; t++) {
        const float* row = &logits[(size_t)t * V];
        int best = 0; float bs = row[0];
        for (int v = 1; v < V; v++) if (row[v] > bs) { bs = row[v]; best = v; }
        if (best == s.targets[t]) ok++;
    }
    return ok;
}

static bool predict_ok(const Sample& s) {
    int total = 0;
    return sample_correct(s, total) == total;
}

static float eval_all(int& correct, int& wrong) {
    correct = 0; wrong = 0;
    int n = dataset_size();
    if (n <= 0) return 0.0f;
    printf("[EVAL] eval_all: %d samples...\n", n);
    auto _t0 = std::chrono::steady_clock::now();
    // [1M-UPGRADE] sample if too large
    int step = 1;
    if (EVAL_SAMPLE_SIZE > 0 && n > EVAL_SAMPLE_SIZE)
        step = std::max(1, n / EVAL_SAMPLE_SIZE);
    for (int i = 0; i < n; i += step) {
        if (g_ctrl_c_pressed) break;
        int total = 0;
        int ok = sample_correct(ds_get(i), total);
        correct += ok; wrong += total - ok;
    }
    int tot = correct + wrong;
    int _sec = (int)std::chrono::duration_cast<std::chrono::seconds>(
                   std::chrono::steady_clock::now() - _t0).count();
    printf("[EVAL] eval_all done: %d correct, %d wrong (%ds)\n", correct, wrong, _sec);
    return (tot > 0) ? (float)correct / tot : 0.0f;
}

// [OBS] Eval on deterministic index range. For small datasets, val split is
// noisy (~16 samples in 79), so treat trend only, not absolute truth.
static float eval_range(int& correct, int& wrong, int start_idx, int end_idx) {
    correct = 0; wrong = 0;
    int n = dataset_size();
    if (start_idx < 0) start_idx = 0;
    if (end_idx < 0 || end_idx > n) end_idx = n;
    if (start_idx >= end_idx) return 0.0f;
    int range = end_idx - start_idx;
    int step = 1;
    if (EVAL_SAMPLE_SIZE > 0 && range > EVAL_SAMPLE_SIZE)
        step = std::max(1, range / EVAL_SAMPLE_SIZE);
    for (int i = start_idx; i < end_idx; i += step) {
        if (g_ctrl_c_pressed) break;
        int total = 0;
        int ok = sample_correct(ds_get(i), total);
        correct += ok; wrong += total - ok;
    }
    int tot = correct + wrong;
    return (tot > 0) ? (float)correct / tot : 0.0f;
}

// [OBS] 80/20 split by index.
static void split_dataset_idx(int& tr_s, int& tr_e, int& va_s, int& va_e) {
    int n = dataset_size();
    tr_s = 0;
    tr_e = (n * 4) / 5;
    va_s = tr_e;
    va_e = n;
    if (tr_e <= tr_s) tr_e = std::min(1, n);
    if (va_e <= va_s) va_s = va_e;
}

// [OBS] Validation loss (CE-only) pada rentang index.
static float compute_epoch_loss_range(int start_idx, int end_idx) {
    int n = dataset_size();
    if (start_idx < 0) start_idx = 0;
    if (end_idx < 0 || end_idx > n) end_idx = n;
    if (start_idx >= end_idx) return -1.0f;
    int range = end_idx - start_idx;
    int step = 1;
    if (EVAL_SAMPLE_SIZE > 0 && range > EVAL_SAMPLE_SIZE)
        step = std::max(1, range / EVAL_SAMPLE_SIZE);
    float total = 0.0f; int valid = 0;
    for (int i = start_idx; i < end_idx; i += step) {
        if (g_ctrl_c_pressed) break;
        bool ok = false;
        float ce = sequence_ce_only(ds_get(i), ok);
        if (ok && std::isfinite(ce)) { total += ce; valid++; }
    }
    return valid > 0 ? total / valid : -1.0f;
}

static float compute_epoch_ce_pure() {
    int n = dataset_size();
    if (n <= 0) return 0.0f;
    printf("[EVAL] compute_epoch_ce_pure: %d samples...\n", n);
    auto _t0 = std::chrono::steady_clock::now();
    int step = 1;
    if (EVAL_SAMPLE_SIZE > 0 && n > EVAL_SAMPLE_SIZE)
        step = std::max(1, n / EVAL_SAMPLE_SIZE);
    float total = 0.0f; int valid = 0;
    for (int i = 0; i < n; i += step) {
        if (g_ctrl_c_pressed) break;
        bool ok = false;
        float ce = sequence_ce_only(ds_get(i), ok);
        if (ok && std::isfinite(ce)) { total += ce; valid++; }
    }
    int _sec = (int)std::chrono::duration_cast<std::chrono::seconds>(
                   std::chrono::steady_clock::now() - _t0).count();
    printf("[EVAL] compute_epoch_ce_pure done (%ds)\n", _sec);
    return valid > 0 ? total / valid : 0.0f;
}