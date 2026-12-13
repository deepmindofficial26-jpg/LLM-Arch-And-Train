// =========================================================
// TRAINING STATS
// =========================================================
struct EpochStat {
    int epoch;
    float accuracy;
    int correct;
    int wrong;
    float lr;
    float loss;
    float perplexity;
    int wrong_count;
    float val_accuracy;
    float overfit_gap;
    float val_loss;
    std::vector<float> expert_usage;   // [MOE] per-expert fraction, empty if dense
};
static std::vector<EpochStat> g_stats_history;
static std::chrono::steady_clock::time_point g_train_start;
static int g_stats_last_epoch = -1;

static float compute_epoch_loss() {
    float total_loss = 0.0f;
    int n = dataset_size();
    if (n <= 0) return 0.0f;
    printf("[EVAL] compute_epoch_loss: %d samples...\n", n);
    auto _t0 = std::chrono::steady_clock::now();
    int step = 1;
    if (EVAL_SAMPLE_SIZE > 0 && n > EVAL_SAMPLE_SIZE)
        step = std::max(1, n / EVAL_SAMPLE_SIZE);
    int valid = 0;
    for (int i = 0; i < n; i += step) {
        if (g_ctrl_c_pressed) break;
        std::vector<float> logits, role_logits;
        float l = sequence_loss(ds_get(i), logits, role_logits);
        if (std::isfinite(l)) { total_loss += l; valid++; }
    }
    int _sec = (int)std::chrono::duration_cast<std::chrono::seconds>(
                   std::chrono::steady_clock::now() - _t0).count();
    printf("[EVAL] compute_epoch_loss done (%ds)\n", _sec);
    return valid > 0 ? total_loss / valid : 0.0f;
}

static const char* compute_status(float acc, float loss, float overfit_gap) {
    (void)loss;
    // [OBS] gap-based labels override raw acc — separates "learned" vs "memorized"
    if (overfit_gap >= 0.20f) return "severe_overfit";
    if (overfit_gap >= 0.10f) return "overfit";
    if (acc >= 0.90f) return "very_good";
    if (acc >= 0.70f) return "good";
    if (acc >= 0.50f) return "neutral";
    if (acc >= 0.30f) return "bad";
    return "very_bad";
}

static bool stop_flag_present() {
    FILE* f = fopen(STOP_FLAG_PATH, "rb");
    if (!f) return false;
    fclose(f);
    return true;
}

static void write_training_stats(int epoch, int max_epochs, float acc, float best,
                                 int c, int w, float lr, float loss, float ppl,
                                 int epochs_no_improve, int wrong_sz,
                                 bool stopped = false, const char* stop_reason = "",
                                 float val_acc = -1.0f, float overfit_gap = -1.0f,
                                 float val_loss = -1.0f) {
    auto now = std::chrono::steady_clock::now();
    int elapsed = (int)std::chrono::duration_cast<std::chrono::seconds>(now - g_train_start).count();

    if (epoch > g_stats_last_epoch) {
        EpochStat es;
        es.epoch = epoch; es.accuracy = acc; es.correct = c; es.wrong = w;
        es.lr = lr; es.loss = loss; es.perplexity = ppl; es.wrong_count = wrong_sz;
        es.val_accuracy = val_acc;
        es.overfit_gap  = overfit_gap;
        es.val_loss     = val_loss;
        if (MOE_ENABLE) es.expert_usage = moe_compute_usage();
        g_stats_history.push_back(es);
        g_stats_last_epoch = epoch;
    }

    FILE* f = fopen("training_stats.json", "w");
    if (!f) return;
    const char* status = compute_status(best, loss, overfit_gap);
    fprintf(f, "{\n");
    fprintf(f, "  \"epoch\": %d,\n", epoch);
    fprintf(f, "  \"max_epochs\": %d,\n", max_epochs);
    fprintf(f, "  \"accuracy\": %.6f,\n", acc);
    fprintf(f, "  \"best_accuracy\": %.6f,\n", best);
    fprintf(f, "  \"val_accuracy\": %.6f,\n", val_acc);
    fprintf(f, "  \"overfit_gap\": %.6f,\n", overfit_gap);
    fprintf(f, "  \"val_loss\": %.6f,\n", val_loss);
    if (MOE_ENABLE) {
        fprintf(f, "  \"expert_usage\": [");
        std::vector<float> usage = moe_compute_usage();
        for (size_t i = 0; i < usage.size(); i++) {
            fprintf(f, "%.6f", usage[i]);
            if (i + 1 < usage.size()) fprintf(f, ", ");
        }
        fprintf(f, "],\n");
    }
    fprintf(f, "  \"correct\": %d,\n", c);
    fprintf(f, "  \"wrong\": %d,\n", w);
    fprintf(f, "  \"learning_rate\": %.8f,\n", lr);
    fprintf(f, "  \"loss\": %.6f,\n", loss);
    fprintf(f, "  \"perplexity\": %.6f,\n", ppl);
    fprintf(f, "  \"epochs_no_improve\": %d,\n", epochs_no_improve);
    fprintf(f, "  \"wrong_samples\": %d,\n", wrong_sz);
    fprintf(f, "  \"dataset_size\": %d,\n", dataset_size());
    fprintf(f, "  \"elapsed_seconds\": %d,\n", elapsed);
    fprintf(f, "  \"status\": \"%s\",\n", status);
    fprintf(f, "  \"stopped\": %s,\n", stopped ? "true" : "false");
    fprintf(f, "  \"stop_reason\": \"%s\",\n", stop_reason ? stop_reason : "");
    fprintf(f, "  \"modern_pack\": %d,\n", MODERN_ENABLE ? 1 : 0);
    fprintf(f, "  \"bin_version\": %u,\n", (unsigned)BIN_VERSION_EFFECTIVE);
    fprintf(f, "  \"total_params\": %zu,\n", count_model_params());
    fprintf(f, "  \"moe_enabled\": %d,\n", MOE_ENABLE ? 1 : 0);
    if (MOE_ENABLE) {
        fprintf(f, "  \"moe_experts\": %d,\n", MOE_EXPERTS);
        fprintf(f, "  \"moe_top_k\": %d,\n", MOE_TOP_K);
    }
    fprintf(f, "  \"sample_mode\": %d,\n", samp_sample_mode());
    fprintf(f, "  \"top_p\": %.4f,\n", samp_top_p());
    fprintf(f, "  \"top_k\": %d,\n", samp_top_k());
    fprintf(f, "  \"temperature\": %.4f,\n", samp_temperature());
    fprintf(f, "  \"repetition_penalty\": %.4f,\n", samp_rep_penalty());
    fprintf(f, "  \"max_new_tokens\": %d,\n", samp_max_new_tokens());
    fprintf(f, "  \"min_new_tokens\": %d,\n", samp_min_new_tokens());
    fprintf(f, "  \"min_confidence\": %.4f,\n", samp_min_confidence());
    fprintf(f, "  \"history\": [\n");
    for (size_t i = 0; i < g_stats_history.size(); i++) {
        const auto& h = g_stats_history[i];
                fprintf(f, "    {\"epoch\": %d, \"accuracy\": %.6f, \"val_accuracy\": %.6f, \"overfit_gap\": %.6f, \"val_loss\": %.6f, \"correct\": %d, \"wrong\": %d, \"lr\": %.8f, \"loss\": %.6f, \"perplexity\": %.4f, \"wrong_count\": %d",
                h.epoch, h.accuracy, h.val_accuracy, h.overfit_gap, h.val_loss, h.correct, h.wrong, h.lr, h.loss, h.perplexity, h.wrong_count);
        if (MOE_ENABLE && !h.expert_usage.empty()) {
            fprintf(f, ", \"expert_usage\": [");
            for (size_t i = 0; i < h.expert_usage.size(); i++) {
                fprintf(f, "%.6f", h.expert_usage[i]);
                if (i + 1 < h.expert_usage.size()) fprintf(f, ", ");
            }
            fprintf(f, "]");
        }
        fprintf(f, "}");
        if (i + 1 < g_stats_history.size()) fprintf(f, ",");
        fprintf(f, "\n");
    }
    fprintf(f, "  ]\n");
    fprintf(f, "}\n");
    fclose(f);
}

