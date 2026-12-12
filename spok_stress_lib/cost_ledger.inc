// =============================================================================
//  §F3 — LEDGER BIAYA  [STE-3 Langkah 2 / §6.4 P.2–P.4]
// -----------------------------------------------------------------------------
//  BATAS JUJUR (wajib tertulis di laporan): multiplisitas diturunkan secara
//  ANALITIK dari struktur kode engine, BUKAN dicegat. Karena itu selisih
//  (residu) antara terukur dan prediksi adalah TEMUAN, bukan kegagalan alat.
// =============================================================================

// ---- Atribusi alokasi: histogram + kalibrasi sidik jari --------------------
struct AllocBucket { std::size_t bytes; unsigned long long count; };

static std::vector<AllocBucket> alloc_histogram() {
    std::vector<AllocBucket> v;
    for (int i = 0; i < g_alloc_nb; i++) {
        AllocBucket b; b.bytes = g_alloc_sz[i]; b.count = g_alloc_ct[i];
        v.push_back(b);
    }
    return v;
}

struct AllocOwner { std::string name; std::vector<std::size_t> sizes; };

// Kalibrasi: panggil tiap primitif TERISOLASI, catat ukuran yang muncul.
// Peta ini yang dipakai menafsirkan histogram langkah latih penuh.
static std::vector<AllocOwner> alloc_calibrate(int L) {
    std::vector<AllocOwner> out;
    int D = g_model.dim, FD = g_scale.fd, H = g_scale.heads;
    if (D <= 0 || L <= 0) return out;
    std::mt19937 rng(99);
    std::vector<float> x(D), go(D), gi(D), hid(FD), outv(D);
    std::vector<float> xs((size_t)L * D), gos((size_t)L * D), gis((size_t)L * D), os((size_t)L * D);
    for (size_t i = 0; i < xs.size(); i++) { xs[i] = 0.01f * (float)(i % 7); gos[i] = 0.01f; }
    for (int i = 0; i < D; i++) { x[i] = 0.01f * (float)(i % 5); go[i] = 0.01f; }

    // [T17] Objek dibangun DI LUAR AllocScope. Alokasi init() adalah tensor
    // parameter, bukan scratch; menyertakannya mencemari sidik jari ukuran.
    FeedForward F0; F0.init(D, FD, rng);
    FeedForward F1; F1.init(D, FD, rng);
    RMSNorm     N2; N2.init(D);
    MultiHeadAttention A3; A3.init(D, H, rng);
    TransformerBlock   B4; B4.init(D, H, FD, rng);
    F1.forward(x.data(), outv.data(), hid);
    std::vector<float> aw3, aw4;
    A3.forward(xs.data(), L, os.data(), aw3);
    B4.forward(xs.data(), L, os.data(), aw4);
    // pemanasan: kapasitas vector internal sudah terbentuk sebelum pengukuran
    F0.forward(x.data(), outv.data(), hid);
    N2.backward(x.data(), go.data(), gi.data(), 0.0f);

    const char* nm[5] = { "FeedForward::forward", "FeedForward::backward",
                          "RMSNorm::backward", "MHA::backward", "Block::backward" };
    for (int k = 0; k < 5; k++) {
        AllocOwner ow; ow.name = nm[k];
        {
            AllocScope as;
            if (k == 0)      { for (int r = 0; r < 3; r++) F0.forward(x.data(), outv.data(), hid); }
            else if (k == 1) { for (int r = 0; r < 3; r++) F1.backward(x.data(), hid, go.data(), gi.data(), 0.0f); }
            else if (k == 2) { for (int r = 0; r < 3; r++) N2.backward(x.data(), go.data(), gi.data(), 0.0f); }
            else if (k == 3) { for (int r = 0; r < 2; r++) A3.backward(xs.data(), aw3, gos.data(), L, gis.data(), 0.0f); }
            else             { B4.backward(xs.data(), L, gos.data(), aw4, gis.data(), 0.0f); }
        }
        std::vector<AllocBucket> h = alloc_histogram();
        for (size_t i = 0; i < h.size(); i++) ow.sizes.push_back(h[i].bytes);
        out.push_back(ow);
    }
    return out;
}

// ---- Biaya satuan terisolasi ----------------------------------------------
static volatile double g_cost_sink = 0.0;   // cegah dead-code elimination

static double unit_forward_ms(const Sample& s, int reps) {
    if (reps <= 0) return 0.0;
    double t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        PerfSample p = perf_forward(s);
        g_cost_sink += p.ms;
    }
    return (now_ms() - t0) / reps;
}

static double unit_train_ms(const Sample& s, int reps) {
    if (reps <= 0) return 0.0;
    double t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        PerfSample p = perf_train(s, 0.0f);
        g_cost_sink += p.ms;
    }
    return (now_ms() - t0) / reps;
}

// Replika PERSIS aritmetika inner-loop optimizer Linear::backward host:
// m/v update, 3 pembagian, 1 sqrt, 2 clamp. Tanpa bagian MAC.
// Ini memisahkan biaya optimizer dari matematika gradien secara TERUKUR.
static double unit_opt_ms_per_elem(int n, int reps) {
    if (n <= 0 || reps <= 0) return 0.0;
    std::vector<float> w(n), m(n, 0.f), v(n, 0.f), g(n);
    for (int i = 0; i < n; i++) { w[i] = 0.01f * (float)(i % 13); g[i] = 0.001f * (float)(i % 7); }
    float b1t = 1.f, b2t = 1.f;
    double t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        b1t *= ADAM_BETA1; b2t *= ADAM_BETA2;
        float bc1 = std::max(1.0f - b1t, BC_FLOOR);
        float bc2 = std::max(1.0f - b2t, BC_FLOOR);
        for (int i = 0; i < n; i++) {
            float gr = g[i];
            m[i] = ADAM_BETA1 * m[i] + (1.0f - ADAM_BETA1) * gr;
            v[i] = ADAM_BETA2 * v[i] + (1.0f - ADAM_BETA2) * gr * gr;
            float mh = m[i] / bc1, vh = v[i] / bc2;
            float upd = clampf(mh / (std::sqrt(vh) + ADAM_EPS) + WEIGHT_DECAY * w[i],
                               -MOMENTUM_CLIP, MOMENTUM_CLIP);
            w[i] = clampf(w[i] - 1e-12f * upd, -WEIGHT_CLIP, WEIGHT_CLIP);
        }
    }
    double ms = (now_ms() - t0) / reps;
    g_cost_sink += (double)w[0];
    return ms / (double)n;
}

// ---- Multiplisitas analitik (dari struktur kode engine) -------------------
struct Multiplicity {
    long attn_fwd, ffn_fc1_fwd, ffn_fc2_fwd, ln_fwd, lmhead_fwd;
    long linear_bwd_calls, rms_bwd_calls;
    unsigned long long opt_elem_per_step;
    long scratch_alloc_per_step;
};

static Multiplicity analytic_multiplicity(int L) {
    Multiplicity M;
    const long nb = (long)g_model.num_blocks;
    const long d  = g_model.dim, fd = g_scale.fd, H = g_scale.heads;
    const long V  = g_model.vocab_size, NC = NCLASSES;
    // forward atensi: sequence_loss(1) + model recompute(1) + block.backward dummy(1)
    M.attn_fwd     = 3 * nb;
    // fc1/gate: 2 forward penuh + block.backward ffn.forward + ffn.backward recompute
    M.ffn_fc1_fwd  = 4 * nb * L;
    M.ffn_fc2_fwd  = 3 * nb * L;
    M.ln_fwd       = 3 * nb * L * 2 + 2 * L;
    M.lmhead_fwd   = 3 * L;
    // backward_linear dipanggil PER TOKEN
    M.linear_bwd_calls = nb * L * 7 + L * 2;      // q,k,v,out,fc1,gate,fc2 + lm,role
    M.rms_bwd_calls    = nb * L * 2 + L;          // ln1,ln2 + final_ln
    // elemen optimizer: grup per-token × L, grup sekali-per-backward × 1
    unsigned long long per_tok_block =
        (unsigned long long)(4*d*d + 4*d)        // qkvo w+b
      + (unsigned long long)(3*d*fd + 2*fd + d)  // ffn w+b
      + (unsigned long long)(d*H + H)            // kit.forget
      + (unsigned long long)(d*d + d);           // kit.gate
    unsigned long long once_block =
        (unsigned long long)(2*d)                // ln1,ln2 gamma
      + (unsigned long long)(2*d)                // qn,kn gamma
      + (unsigned long long)(2*d)                // layerscale
      + (unsigned long long)H                    // kit.sink
      + (unsigned long long)d;                   // kit.shift.th
    M.opt_elem_per_step =
        (unsigned long long)nb * (per_tok_block * (unsigned long long)L + once_block)
      + (unsigned long long)L * (unsigned long long)(d*V + V)      // lm_head
      + (unsigned long long)L * (unsigned long long)(d*NC + NC)    // role_head
      + (unsigned long long)L * (unsigned long long)d              // final_ln
      + (unsigned long long)L * (unsigned long long)d              // embed (per baris)
      + (unsigned long long)L * (unsigned long long)d;             // pos_embed
    M.scratch_alloc_per_step = 0;   // [T1] tidak diasumsikan; diukur di redundancy_ledger()
    return M;
}

// [T19] Basis lr=0 TIDAK seragam: Linear/RMSNorm tetap menjalankan aritmetika
// optimizer, sedangkan modern::adam_tensor return lebih awal. Karena itu biaya
// optimizer DIUKUR terpisah lalu DIKURANGI dari tiap primitif, memakai jumlah
// elemen yang benar-benar disentuh pada lr=0.
struct PrimUnit {
    double rms_raw, ffn_raw, mha_raw, lm_raw, role_raw;
    double opt_elem;
    double rms_math, ffn_math, mha_math, lm_math, role_math;
    PrimUnit() : rms_raw(0), ffn_raw(0), mha_raw(0), lm_raw(0), role_raw(0),
                 opt_elem(0), rms_math(0), ffn_math(0), mha_math(0),
                 lm_math(0), role_math(0) {}
};

static PrimUnit measure_primitives(int L, int reps) {
    PrimUnit U;
    int D = g_model.dim, H = g_scale.heads, FD = g_scale.fd, V = g_model.vocab_size;
    if (D <= 0 || L <= 0 || reps <= 0 || V <= 0) return U;
    U.opt_elem = unit_opt_ms_per_elem(4096, std::max(2, reps / 2));
    std::mt19937 rng(4101);
    std::normal_distribution<float> nd(0.f, 0.3f);
    std::vector<float> x(D), go(D), gi(D), hid(FD), ov(D);
    for (int i = 0; i < D; i++) { x[i] = nd(rng); go[i] = nd(rng); }
    std::vector<float> xs((size_t)L*D), gos((size_t)L*D), gis((size_t)L*D), os((size_t)L*D);
    for (size_t i = 0; i < xs.size(); i++) { xs[i] = 0.01f*(float)(i%7); gos[i] = 0.01f; }

    RMSNorm N; N.init(D); rst_rms(N);
    FeedForward F; F.init(D, FD, rng);
    rst_lin(F.fc1); rst_lin(F.fc2); rst_lin(F.gate);
    MultiHeadAttention A; A.init(D, H, rng);
    rst_lin(A.q_proj); rst_lin(A.k_proj); rst_lin(A.v_proj); rst_lin(A.out_proj);
    rst_kit(A.kit);
    Linear Lm; Lm.init(D, V, rng); rst_lin(Lm);
    Linear Rh; Rh.init(D, NCLASSES, rng); rst_lin(Rh);
    F.forward(x.data(), ov.data(), hid);
    std::vector<float> aw; A.forward(xs.data(), L, os.data(), aw);
    std::vector<float> gv(V, 0.01f), gr(NCLASSES, 0.01f), gvi(D);

    double t0 = now_ms();
    for (int i = 0; i < reps; i++) N.backward(x.data(), go.data(), gi.data(), 0.f);
    U.rms_raw = (now_ms() - t0) / reps;
    t0 = now_ms();
    for (int i = 0; i < reps; i++) F.backward(x.data(), hid, go.data(), gi.data(), 0.f);
    U.ffn_raw = (now_ms() - t0) / reps;
    int rp = std::max(3, reps / 6);
    t0 = now_ms();
    for (int i = 0; i < rp; i++) A.backward(xs.data(), aw, gos.data(), L, gis.data(), 0.f);
    U.mha_raw = (now_ms() - t0) / rp;
    t0 = now_ms();
    for (int i = 0; i < reps; i++) Lm.backward(x.data(), gv.data(), gvi.data(), 0.f);
    U.lm_raw = (now_ms() - t0) / reps;
    t0 = now_ms();
    for (int i = 0; i < reps; i++) Rh.backward(x.data(), gr.data(), gvi.data(), 0.f);
    U.role_raw = (now_ms() - t0) / reps;

    double e_rms  = (double)D;
    double e_ffn  = 3.0*D*FD + 2.0*FD + D;
    double e_mha  = (double)L * 4.0 * (D*D + D);   // kit TIDAK ikut pada lr=0
    double e_lm   = (double)D*V + V;
    double e_role = (double)D*NCLASSES + NCLASSES;
    U.rms_math  = std::max(0.0, U.rms_raw  - e_rms  * U.opt_elem);
    U.ffn_math  = std::max(0.0, U.ffn_raw  - e_ffn  * U.opt_elem);
    U.mha_math  = std::max(0.0, U.mha_raw  - e_mha  * U.opt_elem);
    U.lm_math   = std::max(0.0, U.lm_raw   - e_lm   * U.opt_elem);
    U.role_math = std::max(0.0, U.role_raw - e_role * U.opt_elem);
    return U;
}

// ---- Dekomposisi + rekonsiliasi ------------------------------------------
struct CostSplit {
    double measured_ms, fwd_ms;
    double recompute_ms, grad_math_ms, optimizer_ms;
    double predicted_ms, residual_ms, residual_pct;
    double bwd_fwd_ratio;
    Multiplicity mult;
    int L, reps;
    CostSplit() : measured_ms(0), fwd_ms(0), recompute_ms(0), grad_math_ms(0),
                  optimizer_ms(0), predicted_ms(0), residual_ms(0),
                  residual_pct(0), bwd_fwd_ratio(0), L(0), reps(0) {}
};

static CostSplit cost_decompose(int L, int reps) {
    CostSplit C;
    C.L = L; C.reps = reps;
    Sample s = make_probe_sample(distinct_ids(L));
    if (s.prefix_len <= 0) return C;
    C.fwd_ms      = unit_forward_ms(s, reps);
    C.measured_ms = unit_train_ms(s, reps);
    C.mult        = analytic_multiplicity(L);

    // MAC forward per langkah, untuk normalisasi ms per MAC.
    double macs_fwd = est_fwd_macs_per_token(L) * (double)L;
    double ms_per_mac = (macs_fwd > 0) ? C.fwd_ms / macs_fwd : 0.0;

    // Recompute: forward penuh ke-2 + atensi ke-3 + fc1/gate ke-4 + fc2 ke-3.
    double nb = (double)g_model.num_blocks, d = g_model.dim, fd = g_scale.fd;
    double mac_recomp =
        (macs_fwd)                                       // forward penuh ke-2
      + nb * (double)L * 4.0*d*d                         // atensi ke-3 (qkvo)
      + nb * (double)L * 2.0*d*fd                        // fc1+gate ke-4
      + nb * (double)L * 1.0*d*fd;                       // fc2 ke-3
    C.recompute_ms = mac_recomp * ms_per_mac;

    // [T2] Matematika gradien dari PRIMITIF TERISOLASI (bukan estimasi MAC),
    // sudah dikurangi bagian optimizer (T19).
    PrimUnit U = measure_primitives(L, std::max(6, reps));
    C.grad_math_ms = nb * (U.mha_math + (double)L * (U.ffn_math + 2.0 * U.rms_math))
                   + (double)L * (U.lm_math + U.role_math + U.rms_math);

    // Optimizer TERUKUR: elemen × biaya satuan replika inner-loop.
    double u_opt = unit_opt_ms_per_elem(4096, std::max(2, reps / 2));
    C.optimizer_ms = u_opt * (double)C.mult.opt_elem_per_step;

    C.predicted_ms = C.fwd_ms + C.recompute_ms + C.grad_math_ms + C.optimizer_ms;
    C.residual_ms  = C.measured_ms - C.predicted_ms;
    C.residual_pct = (C.measured_ms > 1e-9) ? 100.0 * C.residual_ms / C.measured_ms : 0.0;
    C.bwd_fwd_ratio = (C.fwd_ms > 1e-9) ? (C.measured_ms - C.fwd_ms) / C.fwd_ms : 0.0;
    return C;
}

// Uji penentu §6.4: rasio train/fwd pada L=1 (atensi nol).
struct CostProbeL1 { double fwd_ms, train_ms, ratio; int reps; };
static CostProbeL1 cost_probe_L1(int reps) {
    CostProbeL1 R; R.fwd_ms = R.train_ms = R.ratio = 0; R.reps = reps;
    Sample s = make_probe_sample(distinct_ids(1));
    if (s.prefix_len <= 0) return R;
    R.fwd_ms   = unit_forward_ms(s, reps);
    R.train_ms = unit_train_ms(s, reps);
    R.ratio    = (R.fwd_ms > 1e-9) ? R.train_ms / R.fwd_ms : 0.0;
    return R;
}

// Ledger redundancy (§6.4 P.4)
struct RedundancyRow {
    std::string op; double need, actual, ratio; bool defined;
    RedundancyRow() : need(0), actual(0), ratio(0), defined(true) {}
};
static std::vector<RedundancyRow> redundancy_ledger(int L) {
    std::vector<RedundancyRow> v;
    Multiplicity M = analytic_multiplicity(L);
    double nb = std::max(1.0, (double)g_model.num_blocks);
    RedundancyRow a; a.op = "attention_forward_per_step";
    a.need = nb; a.actual = (double)M.attn_fwd; a.ratio = a.actual / a.need;
    a.defined = true; v.push_back(a);
    RedundancyRow b; b.op = "optimizer_update_per_weight_per_sample";
    b.need = 1.0; b.actual = (double)L; b.ratio = (double)L;
    b.defined = true; v.push_back(b);
    // [T1] scratch DIUKUR dari histogram satu langkah latih nyata.
    // need=0 -> rasio tak terdefinisi; dilaporkan sebagai hitungan absolut.
    double scratch = 0.0;
    {
        Sample s = make_probe_sample(distinct_ids(L));
        if (s.prefix_len > 0) {
            AllocScope as;
            train_one(s, 0.0f);
            double tot = (double)as.calls();
            double denom = nb * (double)L;
            scratch = (denom > 0.0) ? tot / denom : 0.0;
        }
    }
    RedundancyRow c; c.op = "scratch_alloc_per_token_per_block";
    c.need = 0.0; c.actual = scratch; c.ratio = 0.0; c.defined = false;
    v.push_back(c);
    return v;
}

// Working-set vs cache (§6.5 B.4)
struct CachePressure { double param_mb, churn_mb, churn_per_param; };
static CachePressure cache_pressure(const Sample& s) {
    CachePressure P; P.param_mb = P.churn_mb = P.churn_per_param = 0;
    PerfSample smp = perf_train(s, 0.0f);
    P.param_mb = (double)total_param_count() * 4.0 / 1048576.0;
    P.churn_mb = (double)smp.alloc_bytes / 1048576.0;
    P.churn_per_param = (P.param_mb > 1e-9) ? P.churn_mb / P.param_mb : 0.0;
    return P;
}

// Porsi predict_ok dalam satu epoch (§6.5 B.3)
struct PredictShare { double predict_ms, train_ms, share; int pool; };
static PredictShare predict_ok_share(int pool) {
    PredictShare R; R.predict_ms = R.train_ms = R.share = 0; R.pool = pool;
    int n = dataset_size();
    if (n <= 0 || pool <= 0) return R;
    double t0 = now_ms();
    for (int i = 0; i < pool; i++) { int idx = (int)((long long)i * n / pool); predict_ok(ds_get(idx)); }
    R.predict_ms = now_ms() - t0;
    double t1 = now_ms();
    for (int i = 0; i < pool; i++) { int idx = (int)((long long)i * n / pool); train_one(ds_get(idx), 0.0f); }
    R.train_ms = now_ms() - t1;
    double tot = R.predict_ms + R.train_ms;
    R.share = (tot > 1e-9) ? R.predict_ms / tot : 0.0;
    return R;
}

// Akumulator same-set untuk JSON (menutup D4: rasio harus dari set sama)
static CostSplit g_cost_last;
static CostProbeL1 g_cost_L1;

