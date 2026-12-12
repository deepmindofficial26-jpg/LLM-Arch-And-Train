//  §H L1 — AUDIT GRADIEN PENUH
// =============================================================================
static void fd_push(GradReport& R, const char* tag, int idx, float ana, float num, float tol) {
    R.checks++;
    float rel = std::fabs(ana - num) / (1.0f + std::fabs(ana));
    GradItem it; it.tag = tag; it.idx = idx; it.ana = ana; it.num = num; it.rel = rel;
    bool bad = (!(rel < tol) || !std::isfinite(ana) || !std::isfinite(num));
    if (bad) { R.fails++; R.bad.push_back(it); }
    if (rel > R.max_rel) { R.max_rel = rel; R.worst_tag = tag; R.worst_idx = idx; }
    R.top.push_back(it);
    for (size_t i = 0; i < R.top.size(); i++)
        for (size_t j = i + 1; j < R.top.size(); j++)
            if (R.top[j].rel > R.top[i].rel) { GradItem tmp = R.top[i]; R.top[i] = R.top[j]; R.top[j] = tmp; }
    if (R.top.size() > 8) R.top.resize(8);
}

// --- L1.a Linear: dL/dx -------------------------------------------------------
static void grad_linear(GradReport& R) {
    std::mt19937 rng(11); std::normal_distribution<float> nd(0.f, 0.5f);
    Linear L; L.init(8, 6, rng); rst_lin(L);
    const int n = 8, m = 6;
    std::vector<float> x(n), go(m), gi(n, 0.f), out(m);
    for (int i = 0; i < n; i++) x[i] = nd(rng);
    for (int i = 0; i < m; i++) go[i] = nd(rng);
    auto loss = [&]() -> double {
        L.forward(x.data(), out.data());
        double s = 0; for (int i = 0; i < m; i++) s += (double)go[i] * out[i];
        return s;
    };
    loss();
    L.backward(x.data(), go.data(), gi.data(), 0.f);
    for (int e = 0; e < n; e++) {
        float old = x[e];
        x[e] = old + FD_EPS_LAYER; double lp = loss();
        x[e] = old - FD_EPS_LAYER; double lm = loss();
        x[e] = old;
        fd_push(R, "Linear.dx", e, gi[e], (float)((lp - lm) / (2.0 * FD_EPS_LAYER)), FD_TOL_LAYER);
    }
}

// --- L1.b RMSNorm: dL/dx + probe vektor mati (P1) -----------------------------
static void grad_rmsnorm(GradReport& R) {
    std::mt19937 rng(12); std::normal_distribution<float> nd(0.f, 0.5f);
    const int n = 8;
    RMSNorm N; N.init(n); rst_rms(N);
    std::vector<float> x(n), go(n), gi(n, 0.f), out(n);
    for (int i = 0; i < n; i++) { x[i] = nd(rng); go[i] = nd(rng); }
    auto loss = [&]() -> double {
        N.forward(x.data(), out.data());
        double s = 0; for (int i = 0; i < n; i++) s += (double)go[i] * out[i];
        return s;
    };
    loss();
    N.backward(x.data(), go.data(), gi.data(), 0.f);
    for (int e = 0; e < n; e++) {
        float old = x[e];
        x[e] = old + FD_EPS_LAYER; double lp = loss();
        x[e] = old - FD_EPS_LAYER; double lm = loss();
        x[e] = old;
        fd_push(R, "RMSNorm.dx", e, gi[e], (float)((lp - lm) / (2.0 * FD_EPS_LAYER)), FD_TOL_LAYER);
    }
    std::vector<float> z(n, 0.f), gz(n, 0.f);
    N.backward(z.data(), go.data(), gz.data(), 0.f);
    double gon = l2p(go.data(), n);
    double amp = gon > 0 ? l2(gz) / gon : 0;
    TestResult r = mk("L1.P1", "RMSNorm dead-vector amplification");
    num(r, "grad_amplification", amp);
    num(r, "theoretical_inv", 1.0 / std::sqrt(RMSNORM_EPS));
    r.status = (amp > 100.0) ? ST_WARN : ST_PASS;
    r.detail = (amp > 100.0) ? "vektor mati memperkuat gradien ratusan kali (cliff P1)"
                             : "amplifikasi terkendali";
    if (amp > 100.0)
        g_rep.findings.push_back("P1: RMSNorm pada vektor nol memperkuat gradien ~1/sqrt(RMSNORM_EPS).");
    g_rep.add(r);
}

// --- L1.c FeedForward (SwiGLU): dL/dx ----------------------------------------
static void grad_ffn(GradReport& R) {
    std::mt19937 rng(13); std::normal_distribution<float> nd(0.f, 0.5f);
    const int d = 8, fd = 16;
    FeedForward F; F.init(d, fd, rng);
    rst_lin(F.fc1); rst_lin(F.fc2); rst_lin(F.gate);
    std::vector<float> x(d), go(d), gi(d, 0.f), out(d), hid(fd);
    for (int i = 0; i < d; i++) { x[i] = nd(rng); go[i] = nd(rng); }
    auto loss = [&]() -> double {
        F.forward(x.data(), out.data(), hid);
        double s = 0; for (int i = 0; i < d; i++) s += (double)go[i] * out[i];
        return s;
    };
    loss();
    F.backward(x.data(), hid, go.data(), gi.data(), 0.f);
    for (int e = 0; e < d; e++) {
        float old = x[e];
        x[e] = old + FD_EPS_LAYER; double lp = loss();
        x[e] = old - FD_EPS_LAYER; double lm = loss();
        x[e] = old;
        fd_push(R, "SwiGLU.dx", e, gi[e], (float)((lp - lm) / (2.0 * FD_EPS_LAYER)), FD_TOL_LAYER);
    }
}

// --- L1.d MultiHeadAttention (termasuk kit): dL/dx ---------------------------
static void grad_mha(GradReport& R, const char* tag, int L) {
    std::mt19937 rng(14); std::normal_distribution<float> nd(0.f, 0.5f);
    const int d = 16, h = 4;
    MultiHeadAttention A; A.init(d, h, rng);
    rst_lin(A.q_proj); rst_lin(A.k_proj); rst_lin(A.v_proj); rst_lin(A.out_proj);
    std::fill(A.m_qn.begin(), A.m_qn.end(), 0.f);
    std::fill(A.v_qn.begin(), A.v_qn.end(), 0.f);
    std::fill(A.m_kn.begin(), A.m_kn.end(), 0.f);
    std::fill(A.v_kn.begin(), A.v_kn.end(), 0.f);
    A.b1t_qk = 1.f; A.b2t_qk = 1.f;
    rst_kit(A.kit);
    std::vector<float> x((size_t)L * d), go((size_t)L * d), gi((size_t)L * d, 0.f), out((size_t)L * d);
    for (size_t i = 0; i < x.size(); i++) { x[i] = nd(rng); go[i] = nd(rng); }
    std::vector<float> aw;
    auto loss = [&]() -> double {
        A.forward(x.data(), L, out.data(), aw);
        double s = 0; for (size_t i = 0; i < out.size(); i++) s += (double)go[i] * out[i];
        return s;
    };
    loss();
    std::vector<float> aw_saved = aw;
    A.backward(x.data(), aw_saved, go.data(), L, gi.data(), 0.f);
    for (size_t e = 0; e < x.size(); e++) {
        float old = x[e];
        x[e] = old + FD_EPS_LAYER; double lp = loss();
        x[e] = old - FD_EPS_LAYER; double lm = loss();
        x[e] = old;
        fd_push(R, tag, (int)e, gi[e], (float)((lp - lm) / (2.0 * FD_EPS_LAYER)), FD_TOL_LAYER);
    }
}

// --- L1.e TransformerBlock: dL/dx --------------------------------------------
static void grad_block(GradReport& R, const char* tag, int L) {
    std::mt19937 rng(15); std::normal_distribution<float> nd(0.f, 0.5f);
    const int d = 16, h = 4, fd = 32;
    TransformerBlock B; B.init(d, h, fd, rng);
    rst_rms(B.ln1); rst_rms(B.ln2);
    rst_lin(B.attn.q_proj); rst_lin(B.attn.k_proj);
    rst_lin(B.attn.v_proj); rst_lin(B.attn.out_proj);
    std::fill(B.attn.m_qn.begin(), B.attn.m_qn.end(), 0.f);
    std::fill(B.attn.v_qn.begin(), B.attn.v_qn.end(), 0.f);
    std::fill(B.attn.m_kn.begin(), B.attn.m_kn.end(), 0.f);
    std::fill(B.attn.v_kn.begin(), B.attn.v_kn.end(), 0.f);
    B.attn.b1t_qk = 1.f; B.attn.b2t_qk = 1.f;
    rst_kit(B.attn.kit);
    rst_lin(B.ffn.fc1); rst_lin(B.ffn.fc2); rst_lin(B.ffn.gate);
    std::fill(B.m_as.begin(), B.m_as.end(), 0.f);
    std::fill(B.v_as.begin(), B.v_as.end(), 0.f);
    std::fill(B.m_fs.begin(), B.m_fs.end(), 0.f);
    std::fill(B.v_fs.begin(), B.v_fs.end(), 0.f);
    B.b1t_ls = 1.f; B.b2t_ls = 1.f;
    std::vector<float> x((size_t)L * d), go((size_t)L * d), gi((size_t)L * d, 0.f), out((size_t)L * d);
    for (size_t i = 0; i < x.size(); i++) { x[i] = nd(rng); go[i] = nd(rng); }
    std::vector<float> aw;
    auto loss = [&]() -> double {
        B.forward(x.data(), L, out.data(), aw);
        double s = 0; for (size_t i = 0; i < out.size(); i++) s += (double)go[i] * out[i];
        return s;
    };
    loss();
    std::vector<float> aw_saved = aw;
    B.backward(x.data(), L, go.data(), aw_saved, gi.data(), 0.f);
    for (size_t e = 0; e < x.size(); e++) {
        float old = x[e];
        x[e] = old + FD_EPS_LAYER; double lp = loss();
        x[e] = old - FD_EPS_LAYER; double lm = loss();
        x[e] = old;
        fd_push(R, tag, (int)e, gi[e], (float)((lp - lm) / (2.0 * FD_EPS_LAYER)), FD_TOL_LAYER);
    }
}

// --- L1.f FULL MODEL: dL/d(embedding) via momentum capture -------------------
static int grad_full_model(GradReport& R, int L) {
    reinit_model(); reset_optimizer();
    std::vector<int> ids = distinct_ids(L);
    std::unordered_set<int> seen(ids.begin(), ids.end());
    if ((int)seen.size() != L) return 0;
    Sample s = make_probe_sample(ids);

    double base = probe_objective(s);
    if (!std::isfinite(base)) return 0;

    reset_optimizer();
    train_one(s, 0.0f);

    const float omb = 1.0f - ADAM_BETA1;
    int D = g_model.dim;
    int before = R.checks;
    for (int t = 0; t < L; t++) {
        for (int d = 0; d < D; d++) {
            size_t idx = (size_t)ids[t] * D + d;
            float ana = g_model.m_embed[idx] / omb;
            float old = g_model.embed[idx];
            g_model.embed[idx] = old + FD_EPS_EMBED; double lp = probe_objective(s);
            g_model.embed[idx] = old - FD_EPS_EMBED; double lm = probe_objective(s);
            g_model.embed[idx] = old;
            char tag[64];
            std::snprintf(tag, sizeof(tag), "FullModel.dEmbed.t%d", t);
            fd_push(R, tag, d, ana, (float)((lp - lm) / (2.0 * FD_EPS_EMBED)), FD_TOL);
        }
    }
    return R.checks - before;
}

static bool level1() {
    double t = elapsed();
    GradReport local;

    grad_linear(local);
    grad_rmsnorm(local);
    grad_ffn(local);
    grad_mha(local, "MHA.dx.L1", 1);
    grad_mha(local, "MHA.dx.L5", 5);
    grad_block(local, "Block.dx.L1", 1);
    grad_block(local, "Block.dx.L5", 5);

    setup_fallback();
    int c4 = grad_full_model(local, 4);
    int c12 = 0;
    c12 = grad_full_model(local, MAXLEN);   // [G6] cakupan dijamin
    g_rep.grad.merge(local);

    TestResult r = mk("L1.1", "full-model gradient audit");
    num(r, "checks", local.checks);
    num(r, "fails", local.fails);
    num(r, "max_rel_error", local.max_rel);
    num(r, "fullmodel_L4_checks", c4);
    num(r, "fullmodel_L12_checks", c12);
    r.status = (local.fails == 0) ? ST_PASS : ST_FAIL;
    r.fail = (local.fails == 0) ? 0 : 3;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%d/%d gagal, max rel=%.4g (worst %s[%d])",
                  local.fails, local.checks, local.max_rel,
                  local.worst_tag.c_str(), local.worst_idx);
    r.detail = buf;
    finish(r, t);

    if (local.fails) {
        std::printf("\n=== L1 GRADIENT FAILURES (TIDAK ada perbaikan ditulis) ===\n");
        for (size_t i = 0; i < local.top.size(); i++)
            std::printf("  %-24s [%3d] analytic=%+.6f numeric=%+.6f rel=%.4g\n",
                        local.top[i].tag.c_str(), local.top[i].idx,
                        local.top[i].ana, local.top[i].num, local.top[i].rel);
        std::printf("Total gagal: %d dari %d pemeriksaan.\n", local.fails, local.checks);
        std::printf("Menunggu keputusan Anda sebelum menulis perbaikan file penuh.\n\n");
        g_rep.aborted = true;
        g_rep.abort_reason = "L1 gagal (F3): backward tidak konsisten. L2..L5 dibatalkan.";
        g_rep.findings.push_back("F3: audit gradien menemukan ketidakcocokan; lihat gradient_audit.top di JSON.");
        return false;
    }
    return true;
}

