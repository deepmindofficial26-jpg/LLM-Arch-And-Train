// =============================================================================
//  §F1 — INSTRUMEN PERFORMA & BOTTLENECK  [Poin 3 & 4]
//  Dipakai oleh modul P (profil) dan B (lokalisasi) di spok_stress_tests.h.
// =============================================================================
struct PerfSample {
    double ms;
    unsigned long long alloc_calls, alloc_bytes, tokens;
    double macs;
    PerfSample() : ms(0), alloc_calls(0), alloc_bytes(0), tokens(0), macs(0) {}
};

static PerfSample perf_forward(const Sample& s) {
    PerfSample R;
    int L = s.prefix_len, V = g_model.vocab_size;
    if (L <= 0 || V <= 0) return R;
    std::vector<float> lg((size_t)L * V);
    std::vector<std::vector<float> > aaw;
    AllocScope as; double t0 = now_ms();
    g_model.forward(s.ids, L, lg.data(), aaw);
    R.ms = now_ms() - t0;
    R.alloc_calls = as.calls(); R.alloc_bytes = as.bytes();
    R.tokens = (unsigned long long)L;
    R.macs = est_fwd_macs_per_token(L) * (double)L;
    g_perf.fwd_ms += R.ms; g_perf.fwd_calls += 1ULL; g_perf.fwd_tokens += R.tokens;
    g_perf.alloc_calls += R.alloc_calls; g_perf.alloc_bytes += R.alloc_bytes;
    return R;
}

static PerfSample perf_train(const Sample& s, float lr) {
    PerfSample R;
    if (s.prefix_len <= 0) return R;
    AllocScope as; double t0 = now_ms();
    train_one(s, lr);
    R.ms = now_ms() - t0;
    R.alloc_calls = as.calls(); R.alloc_bytes = as.bytes();
    R.tokens = (unsigned long long)s.prefix_len;
    g_perf.train_ms += R.ms; g_perf.train_calls += 1ULL; g_perf.train_tokens += R.tokens;
    g_perf.alloc_calls += R.alloc_calls; g_perf.alloc_bytes += R.alloc_bytes;
    return R;
}

// Breakdown fase forward: LN vs Attn vs FFN vs residual vs head.
struct PhaseBreakdown {
    double ln_ms, attn_ms, ffn_ms, res_ms, head_ms, total_ms;
    unsigned long long alloc_calls, alloc_bytes;
    PhaseBreakdown() : ln_ms(0), attn_ms(0), ffn_ms(0), res_ms(0),
                       head_ms(0), total_ms(0), alloc_calls(0), alloc_bytes(0) {}
};

static PhaseBreakdown perf_breakdown(const Sample& s, int reps) {
    PhaseBreakdown B;
    int L = s.prefix_len, D = g_model.dim, V = g_model.vocab_size;
    if (L <= 0 || D <= 0 || V <= 0 || reps <= 0) return B;
    int ts = L * D;
    std::vector<float> x(ts), cur(ts), n1(ts), ao(ts), res(ts), n2(ts), fo(ts), out(ts);
    std::vector<float> fh(FFN_DIM), fn(ts), lg((size_t)L * V), aw;
    for (int t = 0; t < L; t++) {
        int id = g_model.safe_id(s.ids[t]);
        std::copy(&g_model.embed[(size_t)id*D], &g_model.embed[(size_t)id*D]+D, &x[t*D]);
        int pos = std::min(t, MAXLEN - 1);
        const float* pe = &g_model.pos_embed[(size_t)pos*D];
        for (int d2 = 0; d2 < D; d2++) x[t*D+d2] += pe[d2];
    }
    AllocScope as; double t_all = now_ms();
    for (int r = 0; r < reps; r++) {
        std::copy(x.begin(), x.end(), cur.begin());
        for (int b = 0; b < g_model.num_blocks; b++) {
            TransformerBlock& blk = g_model.blocks[b];
            double t0 = now_ms();
            for (int t = 0; t < L; t++) blk.ln1.forward(&cur[t*D], &n1[t*D]);
            B.ln_ms += now_ms() - t0;

            t0 = now_ms();
            blk.attn.forward(n1.data(), L, ao.data(), aw);
            B.attn_ms += now_ms() - t0;

            t0 = now_ms();
            for (int i = 0; i < ts; i++) res[i] = cur[i] + blk.attn_scale[i%D]*ao[i];
            for (int t = 0; t < L; t++) blk.ln2.forward(&res[t*D], &n2[t*D]);
            B.res_ms += now_ms() - t0;

            t0 = now_ms();
            for (int t = 0; t < L; t++) blk.ffn.forward(&n2[t*D], &fo[t*D], fh);
            B.ffn_ms += now_ms() - t0;

            t0 = now_ms();
            for (int i = 0; i < ts; i++) out[i] = res[i] + blk.ffn_scale[i%D]*fo[i];
            B.res_ms += now_ms() - t0;
            std::copy(out.begin(), out.end(), cur.begin());
        }
        double t0 = now_ms();
        for (int t = 0; t < L; t++) g_model.final_ln.forward(&cur[t*D], &fn[t*D]);
        for (int t = 0; t < L; t++) {
            g_model.lm_head.forward(&fn[t*D], &lg[(size_t)t*V]);
            modern::LogitGuard::forward(&lg[(size_t)t*V], V);
        }
        B.head_ms += now_ms() - t0;
    }
    B.total_ms = now_ms() - t_all;
    B.alloc_calls = as.calls(); B.alloc_bytes = as.bytes();
    return B;
}
