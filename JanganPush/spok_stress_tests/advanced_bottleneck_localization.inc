// =============================================================================
//  §B2 — LOKALISASI LANJUTAN  [STE-3 §6.5]
// =============================================================================
static void level_bwd_phases() {
    ForceScope fs; EnvScope ev(2);
    double t = elapsed();
    TestResult r = mk("B.2", "backward phase breakdown");
    setup_for_stress(); reinit_model(); reset_optimizer();
    int D = g_model.dim, H = g_scale.heads, FD = g_scale.fd;
    int nb = g_model.num_blocks, V = g_model.vocab_size;
    const int L = std::min(MAXLEN, 12);
    const int reps = g_quick ? 20 : 60;
    std::mt19937 rng(31); std::normal_distribution<float> nd(0.f, 0.3f);
    std::vector<float> x(D), go(D), gi(D), hid(FD), outv(D);
    for (int i = 0; i < D; i++) { x[i] = nd(rng); go[i] = nd(rng); }
    std::vector<float> xs((size_t)L*D), gos((size_t)L*D), gis((size_t)L*D), os((size_t)L*D);
    for (size_t i = 0; i < xs.size(); i++) { xs[i] = 0.01f*(float)(i%7); gos[i] = 0.01f; }
    double u_rms = 0, u_ffn = 0, u_mha = 0, u_lm = 0, u_role = 0;
    { RMSNorm N; N.init(D); rst_rms(N);
      double t0 = now_ms(); for (int i=0;i<reps;i++) N.backward(x.data(), go.data(), gi.data(), 0.f);
      u_rms = (now_ms()-t0)/reps; }
    { FeedForward F; F.init(D, FD, rng); rst_lin(F.fc1); rst_lin(F.fc2); rst_lin(F.gate);
      F.forward(x.data(), outv.data(), hid);
      double t0 = now_ms(); for (int i=0;i<reps;i++) F.backward(x.data(), hid, go.data(), gi.data(), 0.f);
      u_ffn = (now_ms()-t0)/reps; }
    { MultiHeadAttention A; A.init(D, H, rng);
      rst_lin(A.q_proj); rst_lin(A.k_proj); rst_lin(A.v_proj); rst_lin(A.out_proj); rst_kit(A.kit);
      std::vector<float> aw; A.forward(xs.data(), L, os.data(), aw);
      int rp = std::max(4, reps/6);
      double t0 = now_ms(); for (int i=0;i<rp;i++) A.backward(xs.data(), aw, gos.data(), L, gis.data(), 0.f);
      u_mha = (now_ms()-t0)/rp; }
    { Linear Lm; Lm.init(D, V, rng); rst_lin(Lm);
      std::vector<float> gv(V, 0.01f), gvi(D);
      double t0 = now_ms(); for (int i=0;i<reps;i++) Lm.backward(x.data(), gv.data(), gvi.data(), 0.f);
      u_lm = (now_ms()-t0)/reps; }
    { Linear Rh; Rh.init(D, NCLASSES, rng); rst_lin(Rh);
      std::vector<float> gv(NCLASSES, 0.01f), gvi(D);
      double t0 = now_ms(); for (int i=0;i<reps;i++) Rh.backward(x.data(), gv.data(), gvi.data(), 0.f);
      u_role = (now_ms()-t0)/reps; }
    double p_attn = nb * u_mha;
    double p_ffn  = nb * (double)L * u_ffn;
    double p_ln   = (nb*(double)L*2.0 + (double)L) * u_rms;
    double p_head = (double)L * (u_lm + u_role);
    double pred = p_attn + p_ffn + p_ln + p_head;
    Sample s = make_probe_sample(distinct_ids(L));
    double fm = 0, tm = 0; const int RR = 8;
    for (int i=0;i<RR;i++) { fm += perf_forward(s).ms; tm += perf_train(s, 0.0f).ms; }
    double meas = (tm - fm) / RR;
    double sum = (pred > 1e-9) ? pred : 1.0;
    num(r, "L", L); num(r, "reps", reps);
    num(r, "unit_rms_ms", u_rms); num(r, "unit_ffn_ms", u_ffn);
    num(r, "unit_mha_ms", u_mha); num(r, "unit_lm_ms", u_lm); num(r, "unit_role_ms", u_role);
    num(r, "attn_pct", 100.0*p_attn/sum); num(r, "ffn_pct", 100.0*p_ffn/sum);
    num(r, "ln_pct",   100.0*p_ln/sum);   num(r, "head_pct", 100.0*p_head/sum);
    num(r, "predicted_bwd_ms", pred); num(r, "measured_bwd_ms", meas);
    double resid = (meas > 1e-9) ? 100.0*(meas-pred)/meas : 0.0;
    num(r, "residual_pct", resid);
    r.status = (std::fabs(resid) <= 20.0) ? ST_PASS : ST_WARN;
    char buf[224];
    std::snprintf(buf, sizeof(buf), "attn=%.0f%% ffn=%.0f%% ln=%.0f%% head=%.0f%% resid=%.1f%%",
                  100.0*p_attn/sum, 100.0*p_ffn/sum, 100.0*p_ln/sum, 100.0*p_head/sum, resid);
    r.detail = buf;
    if (std::fabs(resid) > 20.0)
        g_rep.findings.push_back("B.2: residu breakdown backward >20% — ada term belum dimodelkan (LayerScale/kit update/alu memori).");
    finish(r, t);
}

static void level_predict_share() {
    ForceScope fs; EnvScope ev(2);
    double t = elapsed();
    TestResult r = mk("B.3", "predict_ok share of epoch");
    setup_for_stress(); reinit_model(); reset_optimizer();
    PredictShare P = predict_ok_share(16);
    num(r, "pool", P.pool);
    num(r, "predict_ms", P.predict_ms); num(r, "train_ms", P.train_ms);
    num(r, "share", P.share);
    bool heavy = P.share > 0.25;
    r.status = heavy ? ST_WARN : ST_PASS;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "deteksi wrong-sample = %.1f%% waktu epoch", 100.0*P.share);
    r.detail = buf;
    if (heavy) g_rep.findings.push_back("B.3: predict_ok memakan >25% epoch — biaya harness, bukan biaya model.");
    finish(r, t);
}

static void level_cache_pressure() {
    ForceScope fs; EnvScope ev(2);
    double t = elapsed();
    TestResult r = mk("B.4", "working-set vs churn");
    setup_for_stress(); reinit_model(); reset_optimizer();
    Sample s = make_probe_sample(distinct_ids(std::min(MAXLEN, 12)));
    CachePressure P = cache_pressure(s);
    num(r, "param_mb", P.param_mb); num(r, "churn_mb", P.churn_mb);
    num(r, "churn_per_param", P.churn_per_param);
    bool hot = P.churn_per_param > 0.5;
    r.status = hot ? ST_WARN : ST_PASS;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "bobot %.2fMB, churn %.2fMB/langkah (%.2fx bobot)",
                  P.param_mb, P.churn_mb, P.churn_per_param);
    r.detail = buf;
    if (hot) g_rep.findings.push_back("B.4: churn heap per langkah > 0.5x ukuran bobot -> lalu lintas memori/cache besar walau alokasi bukan biaya waktu dominan.");
    finish(r, t);
}

