// =============================================================================
struct ValMetrics {
    double ce_all, ce_win, ppl_all, ppl_win;
    double p_all, p_win, acc_all, acc_win;
    long tok_all, tok_win, ok_all, ok_win;
    bool finite;
    ValMetrics() : ce_all(0), ce_win(0), ppl_all(0), ppl_win(0),
                   p_all(0), p_win(0), acc_all(0), acc_win(0),
                   tok_all(0), tok_win(0), ok_all(0), ok_win(0), finite(true) {}
};

static ValMetrics eval_ce_on(const std::vector<Sample>& ds,
                             const std::vector<char>& flags, int cap) {
    ValMetrics M;
    int n = (int)ds.size();
    int limit = (cap > 0) ? std::min(n, cap) : n;
    int V = g_model.vocab_size;
    if (V <= 0) { M.finite = false; return M; }
    double sum_all = 0, sum_win = 0, ps_all = 0, ps_win = 0;
    for (int i = 0; i < limit; i++) {
        const Sample& s = ds[i];
        int L = s.prefix_len;
        if (L <= 0) continue;
        bool win = (i < (int)flags.size()) ? (flags[i] != 0) : false;
        std::vector<float> lg((size_t)L * V);
        std::vector<std::vector<float> > aaw;
        g_model.forward(s.ids, L, lg.data(), aaw);
        for (int t = 0; t < L; t++) {
            const float* row = &lg[(size_t)t * V];
            double mx = row[0]; int best = 0;
            for (int v = 1; v < V; v++) if (row[v] > mx) { mx = row[v]; best = v; }
            double sum = 0;
            for (int v = 0; v < V; v++) {
                double e = std::exp((double)row[v] - mx);
                if (!std::isfinite(e)) { M.finite = false; return M; }
                sum += e;
            }
            if (sum <= 0) { M.finite = false; return M; }
            double pt = std::exp((double)row[s.targets[t]] - mx) / sum;
            double ce = -std::log(std::max(1e-12, pt));
            bool ok = (best == s.targets[t]);
            M.tok_all++; sum_all += ce; ps_all += pt; if (ok) M.ok_all++;
            bool is_sink = win && (t < MODERN_SINK_TOKENS);
            if (!is_sink) {
                M.tok_win++; sum_win += ce; ps_win += pt; if (ok) M.ok_win++;
            }
        }
    }
    if (M.tok_all) {
        M.ce_all = sum_all / M.tok_all; M.ppl_all = std::exp(M.ce_all);
        M.p_all = ps_all / M.tok_all;   M.acc_all = (double)M.ok_all / M.tok_all;
    }
    if (M.tok_win) {
        M.ce_win = sum_win / M.tok_win; M.ppl_win = std::exp(M.ce_win);
        M.p_win = ps_win / M.tok_win;   M.acc_win = (double)M.ok_win / M.tok_win;
    }
    return M;
}

static ValMetrics val_ce_train(int cap = 0)   { return eval_ce_on(g_dataset, g_winflag, cap > 0 ? cap : g_eval_cap); }
static ValMetrics val_ce_holdout(int cap = 0) { return eval_ce_on(g_evalset, g_evalflag, cap > 0 ? cap : g_eval_cap); }

