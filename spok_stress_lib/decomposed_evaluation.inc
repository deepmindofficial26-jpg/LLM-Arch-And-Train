// =============================================================================
//  §D EVALUASI TERDEKOMPOSISI
// =============================================================================
static AccDecomp eval_on(const std::vector<Sample>& ds, const std::vector<char>& flags, int cap) {
    AccDecomp a;
    int n = (int)ds.size();
    int limit = (cap > 0) ? std::min(n, cap) : n;
    int V = g_model.vocab_size;
    if (V <= 0) return a;
    for (int i = 0; i < limit; i++) {
        const Sample& s = ds[i];
        int L = s.prefix_len;
        if (L <= 0) continue;
        bool win = (i < (int)flags.size()) ? (flags[i] != 0) : false;
        std::vector<float> lg((size_t)L * V);
        std::vector<std::vector<float> > aaw;
        {   // [Poin 3/4] ukur waktu + alokasi fase evaluasi
            AllocScope as;
            double t0 = now_ms();
            g_model.forward(s.ids, L, lg.data(), aaw);
            g_perf.eval_ms     += now_ms() - t0;
            g_perf.fwd_calls   += 1ULL;
            g_perf.fwd_tokens  += (unsigned long long)L;
            g_perf.alloc_calls += as.calls();
            g_perf.alloc_bytes += as.bytes();
        }
        for (int t = 0; t < L; t++) {
            const float* row = &lg[(size_t)t * V];
            int best = 0; float bs = row[0];
            for (int v = 1; v < V; v++) if (row[v] > bs) { bs = row[v]; best = v; }
            bool ok = (best == s.targets[t]);
            a.all_tot++; if (ok) a.all_ok++;
            if (win && t < MODERN_SINK_TOKENS) {
                a.sink_tot++; if (ok) a.sink_ok++;
                if (t == 0) { a.p0_tot++; if (ok) a.p0_ok++; }
                if (t == 1) { a.p1_tot++; if (ok) a.p1_ok++; }
            } else {
                a.win_tot++; if (ok) a.win_ok++;
            }
        }
    }
    return a;
}
static AccDecomp eval_train(int cap = 0)   { return eval_on(g_dataset, g_winflag, cap > 0 ? cap : g_eval_cap); }
static AccDecomp eval_holdout(int cap = 0) { return eval_on(g_evalset, g_evalflag, cap > 0 ? cap : g_eval_cap); }

