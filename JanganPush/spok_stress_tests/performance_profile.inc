// =============================================================================
//  §P — PROFIL PERFORMA  [Poin 3]
//  Tier WAJIB. Mengukur forward murni vs train_one (forward+recompute+backward),
//  lalu menurunkan rasio backward dan jumlah alokasi heap per langkah.
//  lr = 0 dipakai agar backward tetap dikerjakan penuh TANPA mengubah bobot.
// =============================================================================
static void level_perf() {
    ForceScope fs;
    double t = elapsed();
    TestResult r = mk("P.1", "throughput & allocation profile");
    setup_for_stress(); reinit_model(); reset_optimizer();

    const int L    = std::min(MAXLEN, 12);
    const int REPS = g_quick ? 8 : 24;
    Sample s = make_probe_sample(distinct_ids(L));

    double f_ms = 0, tr_ms = 0;
    unsigned long long f_ac = 0, f_ab = 0, tr_ac = 0, tr_ab = 0;
    for (int i = 0; i < REPS; i++) {
        PerfSample p = perf_forward(s);
        f_ms += p.ms; f_ac += p.alloc_calls; f_ab += p.alloc_bytes;
    }
    for (int i = 0; i < REPS; i++) {
        PerfSample p = perf_train(s, 0.0f);
        tr_ms += p.ms; tr_ac += p.alloc_calls; tr_ab += p.alloc_bytes;
    }

    const double ms_fwd   = f_ms  / REPS;
    const double ms_train = tr_ms / REPS;
    const double ms_bwd   = (ms_train > ms_fwd) ? (ms_train - ms_fwd) : 0.0;
    const double ratio    = (ms_fwd > 1e-9) ? ms_bwd / ms_fwd : 0.0;
    const double macs     = est_fwd_macs_per_token(L) * (double)L;
    const double tok_s    = (f_ms  > 1e-9) ? (1000.0 * (double)L * REPS / f_ms)  : 0.0;
    const double ttok_s   = (tr_ms > 1e-9) ? (1000.0 * (double)L * REPS / tr_ms) : 0.0;
    const double macs_s   = (f_ms  > 1e-9) ? (macs * REPS / (f_ms / 1000.0))     : 0.0;
    const double ac_fwd   = (double)f_ac  / REPS;
    const double ac_train = (double)tr_ac / REPS;
    const double ab_train = (double)tr_ab / REPS;

    // [Poin 3] isi bwd_ms agar rasio di JSON tidak nol lagi
    g_perf.bwd_ms += ms_bwd * REPS;

    num(r, "L", L); num(r, "reps", REPS);
    num(r, "ms_per_fwd", ms_fwd);
    num(r, "ms_per_train", ms_train);
    num(r, "ms_backward_derived", ms_bwd);
    num(r, "bwd_fwd_ratio", ratio);
    num(r, "fwd_tokens_per_s", tok_s);
    num(r, "train_tokens_per_s", ttok_s);
    num(r, "macs_per_s", macs_s);
    num(r, "alloc_per_fwd", ac_fwd);
    num(r, "alloc_per_train", ac_train);
    num(r, "bytes_per_train", ab_train);
    num(r, "bytes_per_token_train", (L > 0) ? ab_train / L : 0.0);

    bool hot_alloc = (ac_train > 500.0);
    bool bad_ratio = (ratio > 4.0);
    r.status = (hot_alloc || bad_ratio) ? ST_WARN : ST_PASS;
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "fwd=%.2fms train=%.2fms bwd/fwd=%.2f alloc/train=%.0f (%.0fKB)",
                  ms_fwd, ms_train, ratio, ac_train, ab_train / 1024.0);
    r.detail = buf;
    if (hot_alloc) {
        char fb[224];
        std::snprintf(fb, sizeof(fb),
                      "BOTTLENECK: %.0f alokasi heap per langkah latih (%.0f KB). "
                      "Sumber utama: std::vector lokal per-token di FeedForward::forward "
                      "dan TransformerBlock::backward.", ac_train, ab_train / 1024.0);
        g_rep.findings.push_back(fb);
    }
    if (bad_ratio)
        g_rep.findings.push_back("Rasio backward/forward > 4: recompute ganda atau alokasi berlebih di backward.");
    finish(r, t);
}

