// =============================================================================
//  §B — LOKALISASI BOTTLENECK  [Poin 4]
//  Tier WAJIB. Persentase waktu per fase + porsi evaluasi dalam satu epoch.
// =============================================================================
static void level_bottleneck() {
    ForceScope fs;
    double t = elapsed();
    TestResult r = mk("B.1", "phase breakdown & eval share");
    setup_for_stress(); reinit_model(); reset_optimizer();

    const int L    = std::min(MAXLEN, 12);
    const int REPS = g_quick ? 6 : 16;
    Sample s = make_probe_sample(distinct_ids(L));
    PhaseBreakdown PB = perf_breakdown(s, REPS);
    double sum = PB.ln_ms + PB.attn_ms + PB.ffn_ms + PB.res_ms + PB.head_ms;
    if (sum < 1e-9) sum = 1.0;

    num(r, "ln_pct",   100.0 * PB.ln_ms   / sum);
    num(r, "attn_pct", 100.0 * PB.attn_ms / sum);
    num(r, "ffn_pct",  100.0 * PB.ffn_ms  / sum);
    num(r, "res_pct",  100.0 * PB.res_ms  / sum);
    num(r, "head_pct", 100.0 * PB.head_ms / sum);
    num(r, "breakdown_ms_per_rep", PB.total_ms / REPS);
    num(r, "breakdown_alloc_per_rep", (double)PB.alloc_calls / REPS);

    // Porsi evaluasi terhadap satu epoch latih (pool kecil, cap kecil).
    const int ecap = 64, pool = 16;
    int n = dataset_size();
    double t0 = now_ms();
    AccDecomp ae = eval_train(ecap);
    double eval_ms = now_ms() - t0;
    (void)ae;
    double t1 = now_ms();
    for (int i = 0; i < pool && n > 0; i++) {
        int idx = (int)((long long)i * n / pool);
        train_one(ds_get(idx), 0.0f);
    }
    double train_ms = now_ms() - t1;
    double share = (eval_ms + train_ms > 1e-9) ? eval_ms / (eval_ms + train_ms) : 0.0;
    num(r, "eval_ms", eval_ms);
    num(r, "train_ms_pool16", train_ms);
    num(r, "eval_share_of_epoch", share);

    bool eval_heavy = (share > 0.35);
    bool head_heavy = (100.0 * PB.head_ms / sum > 30.0);
    r.status = (eval_heavy || head_heavy) ? ST_WARN : ST_PASS;
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "attn=%.0f%% ffn=%.0f%% head=%.0f%% ln=%.0f%% eval_share=%.0f%%",
                  100.0 * PB.attn_ms / sum, 100.0 * PB.ffn_ms / sum,
                  100.0 * PB.head_ms / sum, 100.0 * PB.ln_ms / sum, 100.0 * share);
    r.detail = buf;
    if (eval_heavy)
        g_rep.findings.push_back("Bottleneck HARNESS: evaluasi memakan >35% waktu epoch. Turunkan eval_cap / naikkan g_eval_every.");
    if (head_heavy)
        g_rep.findings.push_back("lm_head >30% waktu forward: biaya akan naik linear terhadap vocab saat dataset dibesarkan.");
    finish(r, t);
}

