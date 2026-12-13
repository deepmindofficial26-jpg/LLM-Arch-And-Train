// =========================================================
// checkpoint.inc — Ctrl+C handler + checkpoint metadata
// =========================================================
// Menyediakan:
//   - SIGINT handler (Ctrl+C) → set flag, save di epoch boundary
//   - CheckpointMeta struct (metadata + history ringkas)
//   - write_checkpoint_meta() / read_checkpoint_meta()
//
// Format metadata (spok_ckpt.json):
//   {
//     "version": 1,
//     "epoch": 5,
//     "config_hash": 1234567890,
//     "bin_version": 11,
//     "moe_enabled": 1, "modern_enabled": 1, "tokenshift_enabled": 0,
//     "last_acc": 0.85, "last_val_acc": 0.83,
//     "last_loss": 0.45, "last_ppl": 1.52,
//     "best_acc": 0.90, "best_epoch": 5,
//     "elapsed_seconds": 120,
//     "history_tsv": "1\t0.5\t0.5\t...\n2\t0.6\t0.6\t..."
//   }
// =========================================================

#include <csignal>
#include <unistd.h>   // write()

// [CKPT] Ctrl+C flag — signal-safe
// (definisi dipindah ke engine_setup_and_tokenizer.inc agar tersedia
//  sebelum .inc lain yang di-include lebih awal — lihat file tersebut.)

static void _spok_sigint_handler(int sig) {
    (void)sig;
    g_ctrl_c_pressed = 1;
    const char msg[] = "\n[SIGINT] Ctrl+C — menghentikan operasi berjalan...\n";
    ssize_t _ = write(STDERR_FILENO, msg, sizeof(msg) - 1);
    (void)_;
}

static void install_sigint_handler() {
    struct sigaction sa;
    sa.sa_handler = _spok_sigint_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
}

// =========================================================
// CheckpointMeta — metadata + history ringkas
// =========================================================
struct CheckpointMeta {
    bool     valid = false;
    int      version = 1;
    int      epoch = 0;
    uint32_t config_hash = 0;
    uint32_t bin_version = 0;
    bool     moe_enabled = false;
    bool     modern_enabled = false;
    bool     tokenshift_enabled = false;
    float    last_acc = 0.0f;
    float    last_val_acc = -1.0f;
    float    last_loss = 0.0f;
    float    last_ppl = 0.0f;
    float    best_acc = 0.0f;
    int      best_epoch = 0;
    int      elapsed_seconds = 0;
    std::vector<EpochStat> history;
};

static CheckpointMeta g_resume_meta;

// =========================================================
// Config hash — guard agar resume hanya valid dengan config sama
// =========================================================
static uint32_t compute_config_hash() {
    uint32_t h = 2166136261u;
    auto mix = [&](uint32_t v) { h ^= v; h *= 16777619u; };
    mix((uint32_t)DIM);
    mix((uint32_t)N_BLOCKS);
    mix((uint32_t)FFN_DIM);
    mix((uint32_t)GQA_HEADS);
    mix((uint32_t)MAXLEN);
    mix((uint32_t)(MOE_ENABLE ? 1 : 0));
    mix((uint32_t)MOE_EXPERTS);
    mix((uint32_t)(MODERN_ENABLE ? 1 : 0));
    mix((uint32_t)(MODERN_ENABLE_TOKENSHIFT ? 1 : 0));
    return h;
}

// =========================================================
// write_checkpoint_meta — tulis spok_ckpt.json
// History disimpan sebagai TSV (tab-separated) di dalam string,
// jauh lebih ringkas & mudah diparse ulang tanpa dependency JSON.
// =========================================================
static bool write_checkpoint_meta(const char* path) {
    if (!path) return false;
    FILE* f = fopen(path, "w");
    if (!f) return false;

    // Derive best from history (authoritative)
    float best_acc = 0.0f;
    int   best_epoch = 0;
    for (const auto& h : g_stats_history) {
        if (h.accuracy > best_acc) {
            best_acc = h.accuracy;
            best_epoch = h.epoch;
        }
    }

    auto now = std::chrono::steady_clock::now();
    int elapsed = (int)std::chrono::duration_cast<std::chrono::seconds>(
                      now - g_train_start).count();

    float last_acc = 0.0f, last_val_acc = -1.0f, last_loss = 0.0f, last_ppl = 0.0f;
    if (!g_stats_history.empty()) {
        const auto& lh = g_stats_history.back();
        last_acc = lh.accuracy;
        last_val_acc = lh.val_accuracy;
        last_loss = lh.loss;
        last_ppl = lh.perplexity;
    }

    fprintf(f, "{\n");
    fprintf(f, "  \"version\": 1,\n");
    fprintf(f, "  \"epoch\": %d,\n", g_stats_last_epoch);
    fprintf(f, "  \"config_hash\": %u,\n", compute_config_hash());
    fprintf(f, "  \"bin_version\": %u,\n", (unsigned)BIN_VERSION_EFFECTIVE);
    fprintf(f, "  \"moe_enabled\": %d,\n", MOE_ENABLE ? 1 : 0);
    fprintf(f, "  \"modern_enabled\": %d,\n", MODERN_ENABLE ? 1 : 0);
    fprintf(f, "  \"tokenshift_enabled\": %d,\n", MODERN_ENABLE_TOKENSHIFT ? 1 : 0);
    fprintf(f, "  \"last_acc\": %.6f,\n", last_acc);
    fprintf(f, "  \"last_val_acc\": %.6f,\n", last_val_acc);
    fprintf(f, "  \"last_loss\": %.6f,\n", last_loss);
    fprintf(f, "  \"last_ppl\": %.6f,\n", last_ppl);
    fprintf(f, "  \"best_acc\": %.6f,\n", best_acc);
    fprintf(f, "  \"best_epoch\": %d,\n", best_epoch);
    fprintf(f, "  \"elapsed_seconds\": %d,\n", elapsed);
    fprintf(f, "  \"dataset_size\": %d,\n", dataset_size());

    // History as TSV: epoch\taccuracy\tval_accuracy\tloss\tval_loss\tperplexity\tlr\tcorrect\twrong\twrong_count\toverfit_gap
    // [MOE] Jika MoE, tambahkan tab + expert_usage fractions per expert.
    fprintf(f, "  \"history_tsv\": \"");
    for (size_t i = 0; i < g_stats_history.size(); i++) {
        if (i) fprintf(f, "\\n");
        const auto& h = g_stats_history[i];
        fprintf(f, "%d\\t%.6f\\t%.6f\\t%.6f\\t%.6f\\t%.6f\\t%.8f\\t%d\\t%d\\t%d\\t%.6f",
                h.epoch, h.accuracy, h.val_accuracy, h.loss, h.val_loss,
                h.perplexity, h.lr, h.correct, h.wrong, h.wrong_count, h.overfit_gap);
        // [MOE] Append expert_usage (N floats) if present
        for (size_t ei = 0; ei < h.expert_usage.size(); ei++) {
            fprintf(f, "\\t%.6f", h.expert_usage[ei]);
        }
    }
    fprintf(f, "\"\n");
    // [MOE] Also write moe_experts meta (untuk parse kalau MOE_ENABLE beda)
    if (MOE_ENABLE) {
        // (already declared in main JSON — nothing to add here)
    }
    fprintf(f, "}\n");
    fclose(f);
    return true;
}

// =========================================================
// read_checkpoint_meta — parse spok_ckpt.json
// Simple line-by-line parser untuk scalar + TSV history.
// =========================================================
static bool read_checkpoint_meta(const char* path, CheckpointMeta& out) {
    out = CheckpointMeta();
    if (!path) return false;
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::stringstream ss; ss << f.rdbuf();
    std::string text = ss.str();

    auto find_int = [&](const char* key, int def) -> int {
        std::string pat = std::string("\"") + key + "\":";
        auto pos = text.find(pat);
        if (pos == std::string::npos) return def;
        pos += pat.size();
        while (pos < text.size() && (text[pos]==' '||text[pos]=='\t')) pos++;
        bool neg = false;
        if (pos < text.size() && text[pos]=='-') { neg = true; pos++; }
        int v = 0;
        while (pos < text.size() && text[pos]>='0' && text[pos]<='9') {
            v = v * 10 + (text[pos]-'0'); pos++;
        }
        return neg ? -v : v;
    };
    auto find_u32 = [&](const char* key, uint32_t def) -> uint32_t {
        std::string pat = std::string("\"") + key + "\":";
        auto pos = text.find(pat);
        if (pos == std::string::npos) return def;
        pos += pat.size();
        while (pos < text.size() && (text[pos]==' '||text[pos]=='\t')) pos++;
        uint32_t v = 0;
        while (pos < text.size() && text[pos]>='0' && text[pos]<='9') {
            v = v * 10u + (uint32_t)(text[pos]-'0'); pos++;
        }
        return v;
    };
    auto find_flt = [&](const char* key, float def) -> float {
        std::string pat = std::string("\"") + key + "\":";
        auto pos = text.find(pat);
        if (pos == std::string::npos) return def;
        pos += pat.size();
        while (pos < text.size() && (text[pos]==' '||text[pos]=='\t')) pos++;
        char* endp = nullptr;
        float v = std::strtof(text.c_str() + pos, &endp);
        if (endp == text.c_str() + pos) return def;
        return v;
    };

    out.valid = true;
    out.version = find_int("version", 1);
    out.epoch = find_int("epoch", 0);
    out.config_hash = find_u32("config_hash", 0);
    out.bin_version = find_u32("bin_version", 0);
    out.moe_enabled = find_int("moe_enabled", 0) != 0;
    out.modern_enabled = find_int("modern_enabled", 0) != 0;
    out.tokenshift_enabled = find_int("tokenshift_enabled", 0) != 0;
    out.last_acc = find_flt("last_acc", 0.0f);
    out.last_val_acc = find_flt("last_val_acc", -1.0f);
    out.last_loss = find_flt("last_loss", 0.0f);
    out.last_ppl = find_flt("last_ppl", 0.0f);
    out.best_acc = find_flt("best_acc", 0.0f);
    out.best_epoch = find_int("best_epoch", 0);
    out.elapsed_seconds = find_int("elapsed_seconds", 0);

    // Parse history_tsv
    auto hpos = text.find("\"history_tsv\": \"");
    if (hpos != std::string::npos) {
        hpos += strlen("\"history_tsv\": \"");
        // Find end quote — handle escaped \\n
        size_t end = hpos;
        while (end < text.size()) {
            if (text[end] == '"' && (end == 0 || text[end-1] != '\\')) break;
            end++;
        }
        std::string raw = text.substr(hpos, end - hpos);
        // Unescape \\n -> \n
        std::string unesc;
        unesc.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); i++) {
            if (raw[i] == '\\' && i+1 < raw.size() && raw[i+1] == 'n') {
                unesc += '\n'; i++;
            } else {
                unesc += raw[i];
            }
        }
        // Parse lines
        std::istringstream lines(unesc);
        std::string line;
        while (std::getline(lines, line)) {
            if (line.empty()) continue;
            EpochStat es;
            std::istringstream tabs(line);
            std::string fld;
            int idx = 0;
            while (std::getline(tabs, fld, '\t')) {
                if (idx == 0) es.epoch = std::atoi(fld.c_str());
                else if (idx == 1) es.accuracy = std::strtof(fld.c_str(), nullptr);
                else if (idx == 2) es.val_accuracy = std::strtof(fld.c_str(), nullptr);
                else if (idx == 3) es.loss = std::strtof(fld.c_str(), nullptr);
                else if (idx == 4) es.val_loss = std::strtof(fld.c_str(), nullptr);
                else if (idx == 5) es.perplexity = std::strtof(fld.c_str(), nullptr);
                else if (idx == 6) es.lr = std::strtof(fld.c_str(), nullptr);
                else if (idx == 7) es.correct = std::atoi(fld.c_str());
                else if (idx == 8) es.wrong = std::atoi(fld.c_str());
                else if (idx == 9) es.wrong_count = std::atoi(fld.c_str());
                else if (idx == 10) es.overfit_gap = std::strtof(fld.c_str(), nullptr);
                else if (idx >= 11) {
                    // [MOE] expert_usage fields
                    float u = std::strtof(fld.c_str(), nullptr);
                    if (std::isfinite(u)) es.expert_usage.push_back(u);
                }
                idx++;
            }
            if (idx >= 11) out.history.push_back(es);
        }
    }

    return out.valid;
}

// =========================================================
// [MOE] Helper — extract last-N expert_usage dari history untuk console print
// =========================================================
static void print_moe_history_summary(const CheckpointMeta& meta) {
    if (!MOE_ENABLE) return;
    if (meta.history.empty()) {
        printf("[MOE-RESUME] no history di checkpoint\n");
        return;
    }
    printf("[MOE-RESUME] expert usage per epoch (dari checkpoint):\n");
    for (const auto& h : meta.history) {
        if (h.expert_usage.empty()) continue;
        printf("  Ep%3d: ", h.epoch);
        for (size_t ei = 0; ei < h.expert_usage.size(); ei++) {
            printf("e%d=%.1f%% ", (int)ei, h.expert_usage[ei] * 100);
        }
        // Warning kalau ada yang collapse / dead
        float mx = *std::max_element(h.expert_usage.begin(), h.expert_usage.end());
        float mn = *std::min_element(h.expert_usage.begin(), h.expert_usage.end());
        if (mx > MOE_ANOMALY_ROUTER_COLLAPSE_MAX) printf("[collapse!]");
        if (mn < MOE_ANOMALY_DEAD_EXPERT_MIN) printf("[dead!]");
        printf("\n");
    }
}

// =========================================================
// [MOE] Replay anomaly detection dari history (untuk resume &
// diagnosa dari spok_ckpt.json saja).
// =========================================================
static void replay_moe_anomalies_from_history(const std::vector<EpochStat>& history) {
    if (!MOE_ENABLE || history.empty()) return;

    float baseline_loss = history[0].loss;
    float baseline_acc = history[0].accuracy;
    int anomaly_count = 0;

    printf("[MOE-REPLAY] Re-computing anomalies dari %zu epochs (baseline: loss=%.4f acc=%.2f%%)\n",
           history.size(), baseline_loss, baseline_acc * 100);

    for (size_t i = 1; i < history.size(); i++) {
        const auto& h = history[i];
        int ep = h.epoch;

        // 1. Loss spike (first 5 epochs, bukan epoch 0)
        if (i <= 5 && baseline_loss > 0 &&
            h.loss > MOE_ANOMALY_LOSS_SPIKE_FACTOR * baseline_loss) {
            printf("  [REPLAY ep%d] LOSS_SPIKE: loss=%.4f > %.1fx baseline=%.4f\n",
                   ep, h.loss, MOE_ANOMALY_LOSS_SPIKE_FACTOR, baseline_loss);
            anomaly_count++;
        }

        // 2. Acc regression (first 5 epochs)
        if (i <= 5 && h.accuracy < baseline_acc - MOE_ANOMALY_ACC_DROP_THRESHOLD) {
            printf("  [REPLAY ep%d] ACC_REGRESSION: acc=%.2f%% < baseline %.2f%% - %.2f\n",
                   ep, h.accuracy * 100, baseline_acc * 100,
                   MOE_ANOMALY_ACC_DROP_THRESHOLD * 100);
            anomaly_count++;
        }

        // 3. Router collapse & 4. Dead expert & 5. Too uniform
        if (!h.expert_usage.empty()) {
            float mx = *std::max_element(h.expert_usage.begin(), h.expert_usage.end());
            float mn = *std::min_element(h.expert_usage.begin(), h.expert_usage.end());

            if (mx > MOE_ANOMALY_ROUTER_COLLAPSE_MAX) {
                printf("  [REPLAY ep%d] ROUTER_COLLAPSE: max_usage=%.1f%% > %.0f%%\n",
                       ep, mx * 100, MOE_ANOMALY_ROUTER_COLLAPSE_MAX * 100);
                anomaly_count++;
            }
            if (mn < MOE_ANOMALY_DEAD_EXPERT_MIN) {
                printf("  [REPLAY ep%d] DEAD_EXPERT: min_usage=%.2f%% < %.1f%%\n",
                       ep, mn * 100, MOE_ANOMALY_DEAD_EXPERT_MIN * 100);
                anomaly_count++;
            }

            // 5. Usage too uniform (epoch ≥ 5)
            if (i >= 5) {
                float mean = 0.0f;
                for (float u : h.expert_usage) mean += u;
                mean /= (float)h.expert_usage.size();
                float var = 0.0f;
                for (float u : h.expert_usage) var += (u - mean) * (u - mean);
                var /= (float)h.expert_usage.size();
                float std_dev = std::sqrt(var);
                float expected_std = 1.0f / std::sqrt((float)h.expert_usage.size());
                if (mean > 0.05f && std_dev < 0.5f * expected_std) {
                    printf("  [REPLAY ep%d] USAGE_TOO_UNIFORM: std=%.4f < %.4f\n",
                           ep, std_dev, 0.5f * expected_std);
                    anomaly_count++;
                }
            }
        }
    }

    if (anomaly_count == 0) {
        printf("[MOE-REPLAY] \u2713 tidak ada anomali di %zu epochs\n", history.size() - 1);
    } else {
        printf("[MOE-REPLAY] %d anomali ditemukan across %zu epochs\n",
               anomaly_count, history.size() - 1);
    }
}