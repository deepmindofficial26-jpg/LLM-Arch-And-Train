// =============================================================================
//  §N LAPORAN JSON
//  [L4] Bagian "config" kini memuat tiga gerbang verifikasi engine:
//       pos_embed_floats   : > 0 berarti R2 terkompilasi
//       magnitude_guard    : 1 berarti N7 terkompilasi
//       probe_parity_maxdiff: ~0 berarti probe sinkron dengan engine
// =============================================================================
bool Report::write_json(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return false;
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"engine\": \"STE-1\",\n");
    std::fprintf(f, "  \"total_seconds\": %.2f,\n", total_seconds);
    std::fprintf(f, "  \"aborted\": %s,\n", aborted ? "true" : "false");
    std::fprintf(f, "  \"abort_reason\": \"%s\",\n", jesc(abort_reason).c_str());
    std::fprintf(f, "  \"config\": { \"MAXLEN\": %d, \"DIM\": %d, \"N_BLOCKS\": %d, \"HEADS\": %d, \"FFN\": %d, \"BIN_VERSION\": %u },\n",
                 MAXLEN, DIM, N_BLOCKS, GQA_HEADS, FFN_DIM, (unsigned)BIN_VERSION_EFFECTIVE);
    // [L4] gerbang verifikasi engine
    std::fprintf(f, "  \"engine_gates\": { \"pos_embed_floats\": %zu, \"magnitude_guard\": %d, \"probe_parity_maxdiff\": %.8g, \"snapshot_expected\": %zu },\n",
                 g_model.pos_embed.size(),
                 engine_has_magnitude_guard() ? 1 : 0,
                 g_probe_parity_maxdiff,
                 snapshot_expected_size());
// [Poin 3/5] gerbang runtime + skala aktif + profil performa
#ifdef SPOK_STRESS_NO_ALLOC_HOOK
    const int alloc_hook_on = 0;
#else
    const int alloc_hook_on = 1;
#endif
    std::fprintf(f, "  \"runtime_flags\": { \"no_limit\": %d, \"eval_every\": %d, \"train_eval_cap\": %d, \"alloc_hook\": %d },\n",
                 g_no_limit ? 1 : 0, g_eval_every, train_eval_cap(), alloc_hook_on);
    std::fprintf(f, "  \"scale\": { \"d\": %d, \"heads\": %d, \"nb\": %d, \"fd\": %d, \"is_default\": %d },\n",
                 g_scale.d, g_scale.heads, g_scale.nb, g_scale.fd, scale_is_default() ? 1 : 0);
    std::fprintf(f, "  \"perf\": { \"fwd_ms\": %.3f, \"bwd_ms\": %.3f, \"eval_ms\": %.3f, \"probe_ms\": %.3f, \"train_ms\": %.3f, "
                    "\"fwd_calls\": %llu, \"train_calls\": %llu, \"fwd_tokens\": %llu, \"train_tokens\": %llu, "
                    "\"alloc_calls\": %llu, \"alloc_bytes\": %llu, \"bwd_fwd_ratio\": %.4f, "
                    "\"tokens_per_s\": %.2f, \"ms_per_fwd\": %.4f, \"alloc_per_train\": %.2f, \"scope\": \"workload+profiling\" },\n",
                 g_perf.fwd_ms, g_perf.bwd_ms, g_perf.eval_ms, g_perf.probe_ms, g_perf.train_ms,
                 g_perf.fwd_calls, g_perf.train_calls, g_perf.fwd_tokens, g_perf.train_tokens,
                 g_perf.alloc_calls, g_perf.alloc_bytes,
                 // [L10] pakai TOTAL waktu forward (fwd+eval+probe), bukan fwd_ms saja
                 (g_perf.fwd_ms > 1e-9) ? (g_perf.bwd_ms / g_perf.fwd_ms) : 0.0,
                 ((g_perf.fwd_ms + g_perf.eval_ms + g_perf.probe_ms) > 1e-9)
                     ? (1000.0 * (double)g_perf.fwd_tokens /
                        (g_perf.fwd_ms + g_perf.eval_ms + g_perf.probe_ms)) : 0.0,
                 (g_perf.fwd_calls > 0)
                     ? ((g_perf.fwd_ms + g_perf.eval_ms + g_perf.probe_ms) / (double)g_perf.fwd_calls) : 0.0,
                 (g_perf.train_calls > 0) ? ((double)g_perf.alloc_calls / (double)g_perf.train_calls) : 0.0);

    // [STE-3 K9] Seksi C (cost) — dekomposisi same-set + residu.
    // Menutup D4: rasio di sini berasal dari SET PENGUKURAN YANG SAMA,
    // bukan pembilang P.1 dibagi penyebut agregat.
    std::fprintf(f, "  \"cost\": { \"L\": %d, \"reps\": %d, \"measured_ms\": %.4f, \"fwd_ms\": %.4f, "
                    "\"recompute_ms\": %.4f, \"grad_math_ms\": %.4f, \"optimizer_ms\": %.4f, "
                    "\"predicted_ms\": %.4f, \"residual_ms\": %.4f, \"residual_pct\": %.4f, "
                    "\"bwd_fwd_same_set\": %.4f, \"opt_elem_per_step\": %llu, "
                    "\"L1_fwd_ms\": %.4f, \"L1_train_ms\": %.4f, \"L1_ratio\": %.4f, "
                    "\"multiplicity_source\": \"analytic\" },\n",
                 g_cost_last.L, g_cost_last.reps, g_cost_last.measured_ms, g_cost_last.fwd_ms,
                 g_cost_last.recompute_ms, g_cost_last.grad_math_ms, g_cost_last.optimizer_ms,
                 g_cost_last.predicted_ms, g_cost_last.residual_ms, g_cost_last.residual_pct,
                 g_cost_last.bwd_fwd_ratio, g_cost_last.mult.opt_elem_per_step,
                 g_cost_L1.fwd_ms, g_cost_L1.train_ms, g_cost_L1.ratio);
    std::fprintf(f, "  \"params\": { \"core\": %zu, \"total\": %zu, \"core_frac\": %.6f },\n",
                 core_param_count(), total_param_count(), core_param_frac());
    // Cakupan NYATA dari planner (C). Bila planner belum mengisi, fallback
    // ditandai eksplisit lewat field "source" agar tidak dibaca sebagai jaminan.
    {
        int cp = g_cov_planned, ce = g_cov_executed, cs = g_cov_skipped;
        if (cp < 0) { cp = (int)g_rep.tests.size(); ce = cp; cs = 0; }
        std::fprintf(f, "  \"coverage\": { \"planned\": %d, \"executed\": %d, \"skipped\": %d, "
                        "\"source\": \"%s\" },\n",
                     cp, ce, cs, (g_cov_planned >= 0) ? "planner" : "fallback_placeholder");
    }
  
    std::fprintf(f, "  \"modern\": { \"enabled\": %d, \"forget\": %d, \"sink\": %d, \"headgate\": %d, \"logitguard\": %d, \"tokenshift\": %d, \"params\": %d },\n",
                 MODERN_ENABLE ? 1 : 0, MODERN_ENABLE_FORGET ? 1 : 0, MODERN_ENABLE_SINK ? 1 : 0,
                 MODERN_ENABLE_HEADGATE ? 1 : 0, MODERN_ENABLE_LOGITGUARD ? 1 : 0,
                 MODERN_ENABLE_TOKENSHIFT ? 1 : 0, spok_modern_params());

    std::fprintf(f, "  \"gradient_audit\": { \"checks\": %d, \"fails\": %d, \"max_rel\": %.8f, \"worst\": \"%s[%d]\", \"top\": [",
                 grad.checks, grad.fails, grad.max_rel, jesc(grad.worst_tag).c_str(), grad.worst_idx);
    for (size_t i = 0; i < grad.top.size(); i++) {
        const GradItem& g = grad.top[i];
        std::fprintf(f, "%s{\"tag\":\"%s\",\"idx\":%d,\"analytic\":%.8f,\"numeric\":%.8f,\"rel\":%.8f}",
                     i ? "," : "", jesc(g.tag).c_str(), g.idx, g.ana, g.num, g.rel);
    }
    std::fprintf(f, "] },\n");

    std::fprintf(f, "  \"headroom\": [");
    for (size_t i = 0; i < headroom.size(); i++) {
        const HeadroomResult& h = headroom[i];
        std::fprintf(f, "%s{\"axis\":\"%s\",\"operating\":%.6f,\"threshold\":%.6f,\"headroom\":%.6f,\"found\":%s,\"fail\":%d,\"note\":\"%s\"}",
                     i ? "," : "", jesc(h.axis).c_str(), h.operating, h.threshold, h.headroom,
                     h.found ? "true" : "false", h.fail, jesc(h.note).c_str());
    }
    std::fprintf(f, "],\n");

    std::fprintf(f, "  \"findings\": [");
    for (size_t i = 0; i < findings.size(); i++)
        std::fprintf(f, "%s\"%s\"", i ? "," : "", jesc(findings[i]).c_str());
    std::fprintf(f, "],\n");

    std::fprintf(f, "  \"tests\": [\n");
    for (size_t i = 0; i < tests.size(); i++) {
        const TestResult& t = tests[i];
        std::fprintf(f, "    {\"id\":\"%s\",\"name\":\"%s\",\"status\":\"%s\",\"fail\":%d,\"seconds\":%.2f,\"detail\":\"%s\"",
                     jesc(t.id).c_str(), jesc(t.name).c_str(), status_name(t.status), t.fail, t.seconds,
                     jesc(t.detail).c_str());
        for (size_t k = 0; k < t.nums.size(); k++) {
            double v = t.nums[k].second;
            if (std::isfinite(v)) std::fprintf(f, ",\"%s\":%.8g", jesc(t.nums[k].first).c_str(), v);
            else                  std::fprintf(f, ",\"%s\":null", jesc(t.nums[k].first).c_str());
        }
        std::fprintf(f, "}%s\n", (i + 1 < tests.size()) ? "," : "");
    }
    std::fprintf(f, "  ]\n}\n");
    std::fclose(f);
    return true;
}

} // namespace stress

#define SPOK_STRESS_LIB_READY 1
// =============================================================================
//  AKHIR spok_stress_lib.h
// =============================================================================



