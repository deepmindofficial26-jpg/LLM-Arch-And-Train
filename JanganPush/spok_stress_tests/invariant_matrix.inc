//  §V — MATRIKS INVARIAN  [deteksi generik, bukan daftar hipotesis]
// -----------------------------------------------------------------------------
//  Baris  = sifat yang WAJIB berlaku untuk implementasi apa pun yang benar.
//  Kolom  = kondisi operasi (panjang, flag, skala bobot, keadaan optimizer).
//  Sel yang gagal adalah diagnosisnya. Tidak ada nama bug ditanam di sini;
//  pola kegagalan yang menunjuk penyebab.
//  Tier WAJIB (ForceScope) -> tidak dipotong budget.
// =============================================================================
static std::vector<std::string> g_violations;

// Grup kit yang WAJAR diam bila flag-nya mati — bukan bug.
static bool idle_expected(const std::string& n, const bool f[5]) {
    if (n.find("kit.forget") != std::string::npos) return !f[0];
    if (n.find("kit.sink")   != std::string::npos) return !f[1];
    if (n.find("kit.gate")   != std::string::npos) return !f[2];
    if (n.find("kit.shift")  != std::string::npos) return !f[4];
    return false;
}

// ---- V.1/V.2: audit arah atas semua grup yang eksak pada panjang L ----------
static void v_directional(int L, const char* tag) {
    double t = elapsed();
    TestResult r = mk(std::string("V.dir.") + tag, "directional gradient audit");
    setup_fallback(); reinit_model(); reset_optimizer();
    Sample s = make_probe_sample(distinct_ids(L));
    std::vector<ParamRef> inv = param_inventory();
    int aud = 0, bad = 0; double worst = 0; std::string wname = "-";
    std::vector<std::string> fails;
    for (int gi = 0; gi < (int)inv.size(); gi++) {
        DirCheck D = directional_probe(s, 1000u + (unsigned)gi, gi);
        if (!D.auditable) continue;
        aud++;
        if (!D.ok) {
            bad++;
            if (fails.size() < 6) fails.push_back(D.name);
            g_violations.push_back(std::string("dir/") + tag + "/" + D.name);
        }
        if (D.rel > worst) { worst = D.rel; wname = D.name; }
    }
    num(r, "L", L);
    num(r, "groups_total", (double)inv.size());
    num(r, "groups_auditable", aud);
    num(r, "fails", bad);
    num(r, "max_rel", worst);
    r.status = (bad != 0) ? ST_FAIL : ((worst > 0.5 * FD_TOL) ? ST_WARN : ST_PASS);
    if (bad) r.fail = 3;
    char buf[224];
    std::snprintf(buf, sizeof(buf), "%d/%d grup diaudit, %d gagal, max rel=%.4g (%s)",
                  aud, (int)inv.size(), bad, worst, wname.c_str());
    r.detail = buf;
    if (bad) {
        std::string f = std::string("V-dir[") + tag + "]: gradien tidak cocok pada "
                      + std::to_string((long long)bad) + " grup, contoh: ";
        for (size_t i = 0; i < fails.size(); i++) { if (i) f += ", "; f += fails[i]; }
        g_rep.findings.push_back(f);
    }
    finish(r, t);
}

// ---- V.3: partisipasi — detektor parameter yatim ---------------------------
static void v_participation(const bool f[5], int warm, int steps, int L, const char* tag) {
    double t = elapsed();
    TestResult r = mk(std::string("V.part.") + tag, "parameter participation");
    setup_fallback(); reinit_model(); reset_optimizer();
    apply_kit_flags(f[0], f[1], f[2], f[3], f[4]);
    Sample s = make_probe_sample(distinct_ids(L));
    for (int k = 0; k < warm; k++) train_one(s, LR_INITIAL);
    std::vector<ParamMove> M = participation_probe(s, steps, LR_INITIAL);
    int idle_ok = 0, idle_bad = 0; long clipped = 0;
    std::vector<std::string> orphans;
    for (size_t i = 0; i < M.size(); i++) {
        if (M[i].at_clip) clipped++;
        if (M[i].changed != 0) continue;
        if (idle_expected(M[i].name, f)) { idle_ok++; continue; }
        idle_bad++;
        if (orphans.size() < 6) orphans.push_back(M[i].name);
        g_violations.push_back(std::string("part/") + tag + "/" + M[i].name);
    }
    restore_kit_flags_from_config();
    num(r, "groups", (double)M.size());
    num(r, "warm_steps", warm); num(r, "probe_steps", steps); num(r, "L", L);
    num(r, "idle_expected", idle_ok);
    num(r, "idle_unexpected", idle_bad);
    num(r, "groups_at_clip", (double)clipped);
    r.status = (idle_bad == 0) ? ST_PASS : ST_WARN;
    char buf[224];
    std::snprintf(buf, sizeof(buf), "%d grup; diam wajar=%d, diam TANPA sebab=%d, mentok clip=%ld",
                  (int)M.size(), idle_ok, idle_bad, clipped);
    r.detail = buf;
    if (idle_bad) {
        std::string m = std::string("V-part[") + tag + "]: tensor tidak bergerak walau flag aktif: ";
        for (size_t i = 0; i < orphans.size(); i++) { if (i) m += ", "; m += orphans[i]; }
        g_rep.findings.push_back(m);
    }
    finish(r, t);
}

// ---- V.4: kemurnian state pada tiga skala bobot ----------------------------
static void v_purity() {
    const double sc[3] = { 0.01, 1.0, 10.0 };
    const char*  nm[3] = { "w0.01", "w1", "w10" };
    for (int i = 0; i < 3; i++) {
        double t = elapsed();
        TestResult r = mk(std::string("V.pure.") + nm[i], "state purity under weight scale");
        setup_fallback(); reinit_model(); reset_optimizer();
        std::vector<std::vector<float> > bk = scale_all_params(sc[i]);
        int L = std::min(MAXLEN, 8);
        Sample a = make_probe_sample(distinct_ids(L));
        std::vector<int> ids2 = distinct_ids(L);
        int span = std::max(1, g_model.vocab_size - 2);
        for (int k = 0; k < L; k++) ids2[k] = 2 + ((ids2[k] + 5) % span);
        Sample b = make_probe_sample(ids2);
        double rep   = repeat_purity(a, 4);
        double cross = cross_sample_purity(a, b);
        restore_all_params(bk);
        reset_optimizer();
        num(r, "scale", sc[i]);
        num(r, "repeat_maxdiff", rep);
        num(r, "cross_maxdiff", cross);
        bool bad = (rep > 1e-6) || (cross > 1e-6);
        r.status = bad ? ST_FAIL : ST_PASS;
        if (bad) { r.fail = 1; g_violations.push_back(std::string("pure/") + nm[i]); }
        char buf[192];
        std::snprintf(buf, sizeof(buf), "repeat=%.3g cross=%.3g (harus 0)", rep, cross);
        r.detail = buf;
        if (bad)
            g_rep.findings.push_back(std::string("V-pure[") + nm[i]
                + "]: forward tidak murni — ada state yang bocor antar panggilan/sampel.");
        finish(r, t);
    }
}

// ---- V.5: kausalitas — tokenshift {off,on} x L {2, MAXLEN} -----------------
static void v_causality() {
    const int Ls[2] = { 2, MAXLEN };
    for (int sh = 0; sh < 2; sh++) {
        for (int li = 0; li < 2; li++) {
            double t = elapsed();
            char id[48];
            std::snprintf(id, sizeof(id), "V.causal.s%d.L%d", sh, Ls[li]);
            TestResult r = mk(id, "causality (prefix consistency)");
            setup_fallback(); reinit_model(); reset_optimizer();
            apply_kit_flags(MODERN_ENABLE && MODERN_ENABLE_FORGET,
                            MODERN_ENABLE && MODERN_ENABLE_SINK,
                            MODERN_ENABLE && MODERN_ENABLE_HEADGATE,
                            MODERN_ENABLE, sh != 0);
            Sample s = make_probe_sample(distinct_ids(Ls[li]));
            double d = prefix_consistency(s);
            restore_kit_flags_from_config();
            num(r, "tokenshift", sh); num(r, "L", Ls[li]);
            num(r, "max_logit_delta", d);
            bool bad = d > 1e-5;
            r.status = bad ? ST_FAIL : ST_PASS;
            if (bad) {
                r.fail = 1;
                g_violations.push_back(std::string("causal/s") + (sh ? "1" : "0")
                                       + "/L" + std::to_string((long long)Ls[li]));
            }
            char buf[192];
            std::snprintf(buf, sizeof(buf), "delta=%.3g %s", d,
                          bad ? "(KEBOCORAN kausalitas)" : "(kausal utuh)");
            r.detail = buf;
            if (bad) {
                char fb[224];
                std::snprintf(fb, sizeof(fb),
                              "V-causal: prefix tidak konsisten (delta=%.3g) pada tokenshift=%d, L=%d "
                              "-> posisi t ikut membaca token setelahnya.", d, sh, Ls[li]);
                g_rep.findings.push_back(fb);
            }
            finish(r, t);
        }
    }
}

// ---- V.6: independensi ekor ------------------------------------------------
static void v_tail() {
    double t = elapsed();
    TestResult r = mk("V.tail", "tail independence");
    setup_fallback(); reinit_model(); reset_optimizer();
    int L = std::max(1, MAXLEN - 1);
    Sample s = make_probe_sample(distinct_ids(L));
    double d = tail_independence(s, 777u);
    num(r, "L", L); num(r, "max_logit_delta", d);
    bool bad = d > 1e-6;
    r.status = bad ? ST_FAIL : ST_PASS;
    if (bad) { r.fail = 1; g_violations.push_back("tail"); }
    char buf[192];
    std::snprintf(buf, sizeof(buf), "delta=%.3g (isi di luar prefix harus tak berpengaruh)", d);
    r.detail = buf;
    if (bad) g_rep.findings.push_back("V-tail: isi ids di luar prefix_len mengubah logit -> engine membaca melewati batas sampel.");
    finish(r, t);
}

// ---- V.7: peta sel gagal ---------------------------------------------------
static void v_summary() {
    double t = elapsed();
    TestResult r = mk("V.map", "invariant violation map");
    num(r, "violations", (double)g_violations.size());
    r.status = g_violations.empty() ? ST_PASS : ST_WARN;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%d sel gagal dari seluruh matriks", (int)g_violations.size());
    r.detail = buf;
    if (!g_violations.empty()) {
        std::string m = "V-map sel gagal: ";
        size_t lim = std::min((size_t)12, g_violations.size());
        for (size_t i = 0; i < lim; i++) { if (i) m += " | "; m += g_violations[i]; }
        g_rep.findings.push_back(m);
    }
    finish(r, t);
}

