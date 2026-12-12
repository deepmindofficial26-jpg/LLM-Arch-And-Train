// =============================================================================
//  §M L6 — GENERASI (F8) & DISKONTINUITAS JENDELA (P11)
// =============================================================================
static void level_gen() {
    ForceScope fs;   // [T9] F8 + P11 = tier TERJAMIN
    double t = elapsed();
    TestResult r = mk("L6.gen", "generation sanity (F8)");
    setup_fallback(); reinit_model(); reset_optimizer();
    TrainCfg C; C.max_epochs = g_quick ? 5 : g_res.gen_epochs; C.max_samples = 48;  
    C.target = 1.01f; C.window_metric = true;
    train_mirror(C);

    int bad_tok = 0, total = 0, rep = 0, runs = 0;
    for (int i = 0; i < dataset_size() && runs < 8; i++) {
        const Sample& s = ds_get(i);
        if (s.prefix_len < 1) continue;
        int out[GEN_MAX_NEW_TOKENS];
        int n = spok_generate(s.ids, 1, out, GEN_MAX_NEW_TOKENS);
        runs++;
        std::unordered_set<int> uniq;
        for (int k = 0; k < n; k++) {
            total++;
            if (out[k] == 0 || out[k] == 1) bad_tok++;
            uniq.insert(out[k]);
        }
        if (n > 0 && (double)uniq.size() / n < 0.5) rep++;
    }
    num(r, "tokens", total); num(r, "pad_unk_tokens", bad_tok);
    num(r, "repetitive_runs", rep); num(r, "runs", runs);
    bool f8 = (bad_tok > 0) || (runs > 0 && (double)rep / runs > 0.5);
    r.status = f8 ? ST_FAIL : ST_PASS;
    r.fail = f8 ? 8 : 0;
    r.detail = f8 ? "generasi memancarkan pad/unk atau repetisi berlebih" : "generasi bersih";
    if (f8) g_rep.findings.push_back("F8: kualitas generasi buruk (pad/unk atau repetisi).");
    finish(r, t);

    // P11: diskontinuitas saat jendela digeser (ctx.erase(begin()+2))
    if (out_of_time(90.0)) { skip("L6.P11", "window-eviction discontinuity"); return; }
    double t2 = elapsed();
    TestResult r2 = mk("L6.P11", "window-eviction discontinuity");
    int V = g_model.vocab_size;
    std::vector<int> ctx = distinct_ids(MAXLEN);
    if ((int)ctx.size() < 3 || V <= 1) {
        r2.status = ST_SKIP; r2.detail = "vocab terlalu kecil untuk uji eviksi";
        finish(r2, t2); return;
    }

    std::vector<float> l1((size_t)ctx.size() * V);
    std::vector<std::vector<float> > aw;
    g_model.forward(ctx.data(), (int)ctx.size(), l1.data(), aw);
    std::vector<double> p1(V);
    {
        const float* row = &l1[(size_t)(ctx.size() - 1) * V];
        double mx = row[0], sum = 0;
        for (int v = 1; v < V; v++) mx = std::max(mx, (double)row[v]);
        for (int v = 0; v < V; v++) { p1[v] = std::exp((double)row[v] - mx); sum += p1[v]; }
        if (sum <= 0) sum = 1;
        for (int v = 0; v < V; v++) p1[v] /= sum;
    }

    std::vector<int> ctx2 = ctx;
    ctx2.erase(ctx2.begin() + 2);
    ctx2.push_back(ctx.back());
    std::vector<float> l2v((size_t)ctx2.size() * V);
    g_model.forward(ctx2.data(), (int)ctx2.size(), l2v.data(), aw);

    double kl = 0; int top1a = 0, top1b = 0;
    {
        const float* row = &l2v[(size_t)(ctx2.size() - 1) * V];
        double mx = row[0], sum = 0;
        for (int v = 1; v < V; v++) mx = std::max(mx, (double)row[v]);
        std::vector<double> p2(V);
        for (int v = 0; v < V; v++) { p2[v] = std::exp((double)row[v] - mx); sum += p2[v]; }
        if (sum <= 0) sum = 1;
        for (int v = 0; v < V; v++) p2[v] /= sum;
        for (int v = 0; v < V; v++)
            if (p1[v] > 1e-12 && p2[v] > 1e-12) kl += p1[v] * std::log(p1[v] / p2[v]);
        for (int v = 1; v < V; v++) {
            if (p1[v] > p1[top1a]) top1a = v;
            if (p2[v] > p2[top1b]) top1b = v;
        }
    }
    num(r2, "kl_divergence", kl);
    num(r2, "top1_changed", (top1a != top1b) ? 1 : 0);
    num(r2, "ctx_len", (double)ctx2.size());
    r2.status = (kl > 1.0) ? ST_WARN : ST_PASS;
    r2.detail = (kl > 1.0) ? "eviksi jendela mengubah distribusi tajam (P11)"
                           : "pergeseran jendela mulus";
    if (kl > 1.0) g_rep.findings.push_back("P11: eviksi konteks (ctx.erase(begin()+2)) menyebabkan lompatan distribusi.");
    finish(r2, t2);
}

} // namespace stress

#define SPOK_STRESS_TESTS_READY 1
// =============================================================================
//  AKHIR spok_stress_tests.h
// =============================================================================



