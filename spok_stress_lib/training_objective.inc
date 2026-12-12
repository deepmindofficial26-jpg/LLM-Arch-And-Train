// -----------------------------------------------------------------------------
//  Objektif EKSAK yang dikodekan oleh dl/drole milik train_one():
//    L = (1/L) Σ_t [ smoothedCE + ROLE_W * roleCE + zloss ]
//  Dipakai untuk finite-difference L1. sequence_loss() host memakai log(p+1e-9)
//  dan CE keras; selisihnya ~1e-7 relatif, jauh di bawah toleransi.
// -----------------------------------------------------------------------------
static double probe_objective(const Sample& s) {
    int L = s.prefix_len, V = g_model.vocab_size;
    if (L <= 0 || V <= 0) return 0.0;
    std::vector<float> lg((size_t)L * V), rl((size_t)L * NCLASSES);
    std::vector<std::vector<float> > aaw;
    {   // [Poin 3/4] ukur waktu + alokasi fase probe-objective
        AllocScope as;
        double t0 = now_ms();
        g_model.forward(s.ids, L, lg.data(), aaw, rl.data());
        g_perf.probe_ms    += now_ms() - t0;
        g_perf.fwd_calls   += 1ULL;
        g_perf.fwd_tokens  += (unsigned long long)L;
        g_perf.alloc_calls += as.calls();
        g_perf.alloc_bytes += as.bytes();
    }
    for (size_t i = 0; i < lg.size(); i++) if (!std::isfinite(lg[i])) return INFINITY;
    for (size_t i = 0; i < rl.size(); i++) if (!std::isfinite(rl[i])) return INFINITY;
    double total = 0.0;
    const double eps = LABEL_SMOOTHING;
    for (int t = 0; t < L; t++) {
        const float* row = &lg[(size_t)t * V];
        double mx = row[0];
        for (int v = 1; v < V; v++) mx = std::max(mx, (double)row[v]);
        double sum = 0;
        for (int v = 0; v < V; v++) sum += std::exp((double)row[v] - mx);
        if (sum <= 0) return INFINITY;
        double logZ = mx + std::log(sum);
        double lp_t = (double)row[s.targets[t]] - logZ;
        double sum_lp = 0;
        for (int v = 0; v < V; v++) sum_lp += (double)row[v] - logZ;
        total += -((1.0 - eps) * lp_t + (eps / V) * sum_lp);

        const float* rr = &rl[(size_t)t * NCLASSES];
        double rmx = rr[0];
        for (int c = 1; c < NCLASSES; c++) rmx = std::max(rmx, (double)rr[c]);
        double rsum = 0;
        for (int c = 0; c < NCLASSES; c++) rsum += std::exp((double)rr[c] - rmx);
        if (rsum <= 0) return INFINITY;
        double rlogZ = rmx + std::log(rsum);
        total += ROLE_LOSS_WEIGHT * (-((double)rr[s.labels[t]] - rlogZ));

        total += (double)modern::LogitGuard::loss_add(row, V);
    }
    return total / L;
}

static Sample make_probe_sample(const std::vector<int>& wid) {
    Sample s;
    for (int i = 0; i < MAXLEN; i++) { s.ids[i] = 0; s.targets[i] = 0; s.labels[i] = 0; }
    int len = std::min((int)wid.size(), MAXLEN);
    int eos = eos_id();
    for (int i = 0; i < len; i++) {
        s.ids[i]     = wid[i];
        s.targets[i] = (i + 1 < len) ? wid[i + 1] : eos;
        s.labels[i]  = (i + 1 < len) ? std::min(i + 2, NCLASSES - 1) : 0;
    }
    s.prefix_len = len;
    s.next_word  = s.targets[len - 1];
    return s;
}

static std::vector<int> distinct_ids(int L) {
    std::vector<int> ids;
    int V = g_model.vocab_size;
    for (int k = 2; k < V && (int)ids.size() < L; k++) ids.push_back(k);
    while ((int)ids.size() < L) ids.push_back(2);
    return ids;
}

// train_one versi probe: bobot role bisa diskalakan (sumbu P9).
static void probe_train_one(const Sample& s, float lr, float role_mult) {
    if (role_mult == 1.0f) { train_one(s, lr); return; }
    std::vector<float> logits, role_logits;
    float loss = sequence_loss(s, logits, role_logits);
    if (!std::isfinite(loss)) return;
    int L = s.prefix_len, V = g_model.vocab_size;
    float eps = LABEL_SMOOTHING;
    std::vector<float> dl(logits.size(), 0.f), drole(role_logits.size(), 0.f);
    for (int t = 0; t < L; t++) {
        const float* row = &logits[(size_t)t * V];
        float mx = row[0];
        for (int v = 1; v < V; v++) mx = std::max(mx, row[v]);
        float sum = 0; std::vector<float> p(V);
        for (int v = 0; v < V; v++) { p[v] = std::exp(row[v] - mx); sum += p[v]; }
        if (sum <= 0) return;
        for (int v = 0; v < V; v++) p[v] /= sum;
        for (int v = 0; v < V; v++)
            dl[(size_t)t * V + v] = (p[v] - (v == s.targets[t] ? (1.f - eps) : 0.f) - eps / V) / L;
        const float* rr = &role_logits[(size_t)t * NCLASSES];
        float rmx = rr[0];
        for (int c = 1; c < NCLASSES; c++) rmx = std::max(rmx, rr[c]);
        float rsum = 0; std::vector<float> q(NCLASSES);
        for (int c = 0; c < NCLASSES; c++) { q[c] = std::exp(rr[c] - rmx); rsum += q[c]; }
        if (rsum <= 0) return;
        for (int c = 0; c < NCLASSES; c++) q[c] /= rsum;
        for (int c = 0; c < NCLASSES; c++)
            drole[(size_t)t * NCLASSES + c] =
                role_mult * ROLE_LOSS_WEIGHT * (q[c] - (c == s.labels[t] ? 1.f : 0.f)) / L;
    }
    g_model.backward(s.ids, L, dl.data(), lr, drole.data());
}

