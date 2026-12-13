// =========================================================
// moe_anomaly.inc — Anomaly detection & usage tracking untuk MoE
// =========================================================
// Aktif hanya jika MOE_ENABLE=true (runtime if).
// Tracking:
//   - Expert usage fraction per epoch (counts accumulated during train_one)
//   - Detection: router collapse, dead expert, loss spike, acc regression, usage too uniform
// =========================================================

static std::vector<int> g_moe_cum_counts;   // (n_blocks * n_experts)
static int g_moe_cum_tokens = 0;

static void moe_reset_epoch_stats() {
    int total_slots = g_model.num_blocks * MOE_EXPERTS;
    if ((int)g_moe_cum_counts.size() != total_slots)
        g_moe_cum_counts.assign(total_slots, 0);
    else
        std::fill(g_moe_cum_counts.begin(), g_moe_cum_counts.end(), 0);
    g_moe_cum_tokens = 0;
}

static void moe_accumulate_expert_usage(const TrainingCache& cache) {
    int total_slots = g_model.num_blocks * MOE_EXPERTS;
    if ((int)g_moe_cum_counts.size() != total_slots)
        g_moe_cum_counts.assign(total_slots, 0);
    int K = MOE_TOP_K;
    for (int b = 0; b < g_model.num_blocks; b++) {
        const auto& ffn_c = cache.block_caches[b].ffn;
        if (!ffn_c.valid) continue;
        int n_sel = (int)ffn_c.selected_expert.size();
        if (n_sel != ffn_c.seq_len * K) continue;   // guard: cache harus konsisten
        for (int idx = 0; idx < n_sel; idx++) {
            int e = ffn_c.selected_expert[idx];
            if (e < 0 || e >= MOE_EXPERTS) continue;
            g_moe_cum_counts[b * MOE_EXPERTS + e]++;
        }
        g_moe_cum_tokens += n_sel;                  // = T * K
    }
}

static std::vector<float> moe_compute_usage() {
    std::vector<float> usage(MOE_EXPERTS, 0.0f);
    if (g_moe_cum_tokens <= 0) return usage;
    for (int e = 0; e < MOE_EXPERTS; e++) {
        int sum = 0;
        for (int b = 0; b < g_model.num_blocks; b++)
            sum += g_moe_cum_counts[b * MOE_EXPERTS + e];
        usage[e] = (float)sum / (float)g_moe_cum_tokens;
    }
    return usage;
}

struct MoEAnomalyReport {
    bool router_collapse = false;
    bool dead_expert = false;
    bool loss_spike = false;
    bool acc_regression = false;
    bool usage_too_uniform = false;
    std::string details;
    bool has_any() const {
        return router_collapse || dead_expert || loss_spike ||
               acc_regression || usage_too_uniform;
    }
};

struct MoEAnomalyDetector {
    bool enabled = false;
    float baseline_loss = -1.0f;
    float baseline_acc = -1.0f;
    int epochs_since_moe = 0;
    int total_anomalies = 0;

    MoEAnomalyReport observe(float loss, float acc,
                             const std::vector<float>& usage) {
        MoEAnomalyReport r;
        if (!enabled) return r;
        epochs_since_moe++;

        char buf[256];

        // 1. Loss spike (first 5 epochs)
        if (epochs_since_moe <= 5 && baseline_loss > 0 &&
            loss > MOE_ANOMALY_LOSS_SPIKE_FACTOR * baseline_loss) {
            r.loss_spike = true;
            snprintf(buf, sizeof(buf),
                     "  loss_spike: %.4f > %.1fx baseline (%.4f)\n",
                     loss, MOE_ANOMALY_LOSS_SPIKE_FACTOR, baseline_loss);
            r.details += buf;
        }

        // 2. Acc regression (first 5 epochs)
        if (epochs_since_moe <= 5 && baseline_acc >= 0 &&
            acc < baseline_acc - MOE_ANOMALY_ACC_DROP_THRESHOLD) {
            r.acc_regression = true;
            snprintf(buf, sizeof(buf),
                     "  acc_regression: %.4f < baseline %.4f - %.2f\n",
                     acc, baseline_acc, MOE_ANOMALY_ACC_DROP_THRESHOLD);
            r.details += buf;
        }

        // 3. Router collapse & 4. Dead expert
        if (!usage.empty()) {
            float mx = usage[0];
            for (float u : usage) if (u > mx) mx = u;
            if (mx > MOE_ANOMALY_ROUTER_COLLAPSE_MAX) {
                r.router_collapse = true;
                snprintf(buf, sizeof(buf),
                         "  router_collapse: max usage %.1f%% > %.0f%%\n",
                         mx * 100, MOE_ANOMALY_ROUTER_COLLAPSE_MAX * 100);
                r.details += buf;
            }
            for (int i = 0; i < (int)usage.size(); i++) {
                if (usage[i] < MOE_ANOMALY_DEAD_EXPERT_MIN) {
                    r.dead_expert = true;
                    snprintf(buf, sizeof(buf),
                             "  dead_expert: e%d usage %.2f%% < %.1f%%\n",
                             i, usage[i] * 100, MOE_ANOMALY_DEAD_EXPERT_MIN * 100);
                    r.details += buf;
                }
            }

            // 5. Usage too uniform (only after epoch 5)
            if (epochs_since_moe >= 5) {
                float mean = 0.0f;
                for (float u : usage) mean += u;
                mean /= (float)usage.size();
                float var = 0.0f;
                for (float u : usage) var += (u - mean) * (u - mean);
                var /= (float)usage.size();
                float std_dev = std::sqrt(var);
                // [FIX] Threshold sebelumnya salah. expected_std = 1/sqrt(N) itu std
                // untuk COLLAPSE (1 expert dominan), bukan uniform. Uniform = std 0.
                // Data empiris: uniform<0.02, sehat 0.05-0.15, collapse>0.30.
                if (mean > 0.05f && std_dev < 0.02f) {
                    r.usage_too_uniform = true;
                    snprintf(buf, sizeof(buf),
                             "  usage_too_uniform: std %.4f < 0.02\n",
                             std_dev);
                    r.details += buf;
                }
            }
        }

        if (r.has_any()) total_anomalies++;
        return r;
    }
};

static MoEAnomalyDetector g_moe_anomaly;