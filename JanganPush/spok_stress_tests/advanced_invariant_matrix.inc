// =============================================================================
//  §V2 — MATRIKS INVARIAN LANJUTAN  [STE-3 Langkah 4 / K2]
// =============================================================================

// V.dir pada sumbu bobot x keadaan — menutup D1
static void v_directional_cond(int L, double wscale, int warm, const char* tag) {
    double t = elapsed();
    TestResult r = mk(std::string("V.dir.") + tag, "directional audit (condition sweep)");
    setup_fallback(); reinit_model(); reset_optimizer();
    Sample s = make_probe_sample(distinct_ids(L));
    for (int k = 0; k < warm; k++) train_one(s, LR_INITIAL);
    std::vector<std::vector<float> > bk = scale_all_params(wscale);
    std::vector<ParamRef> inv = param_inventory();
    int aud = 0, bad = 0; double worst = 0; std::string wname = "-";
    std::vector<std::string> fails;
    for (int gi = 0; gi < (int)inv.size(); gi++) {
        DirCheck D = directional_probe(s, 2000u + (unsigned)gi, gi);
        if (!D.auditable) continue;
        aud++;
        if (!D.ok) {
            bad++;
            if (fails.size() < 6) fails.push_back(D.name);
            g_violations.push_back(std::string("dir/") + tag + "/" + D.name);
        }
        if (D.rel > worst) { worst = D.rel; wname = D.name; }
    }
    restore_all_params(bk); reset_optimizer();
    num(r, "L", L); num(r, "weight_scale", wscale); num(r, "warm_steps", warm);
    num(r, "groups_auditable", aud); num(r, "fails", bad); num(r, "max_rel", worst);
    r.status = (bad != 0) ? ST_FAIL : ((worst > 0.5 * FD_TOL) ? ST_WARN : ST_PASS);
    if (bad) r.fail = 3;
    char buf[224];
    std::snprintf(buf, sizeof(buf), "w=%.2g warm=%d: %d grup, %d gagal, max rel=%.4g (%s)",
                  wscale, warm, aud, bad, worst, wname.c_str());
    r.detail = buf;
    if (bad) {
        std::string f = std::string("V-dir[") + tag + "]: ";
        for (size_t i = 0; i < fails.size(); i++) { if (i) f += ", "; f += fails[i]; }
        g_rep.findings.push_back(f);
    }
    finish(r, t);
}

// V.fid — fidelitas arah pada lr NYATA (menutup D2). L=1 agar semua grup eksak.
static void v_fidelity_one(float lr, const char* tag) {
    double t = elapsed();
    TestResult r = mk(std::string("V.fid.") + tag, "one-step direction fidelity (L=1, bukan drift per-token)");
    setup_fallback(); reinit_model(); reset_optimizer();
    Sample s = make_probe_sample(distinct_ids(1));
    std::vector<ParamRef> inv = param_inventory();
    long moved = 0, agree = 0; int aud = 0, bad = 0;
    double worst = 1.0; std::string wname = "-";
    std::vector<std::string> fails;
    for (int gi = 0; gi < (int)inv.size(); gi++) {
        FidCheck F = fidelity_probe(s, gi, lr);
        if (!F.auditable || F.moved == 0) continue;
        aud++; moved += F.moved; agree += F.agree;
        if (F.fidelity < worst) { worst = F.fidelity; wname = F.name; }
        if (F.fidelity < 0.90) {
            bad++;
            if (fails.size() < 6) fails.push_back(F.name);
            g_violations.push_back(std::string("fid/") + tag + "/" + F.name);
        }
    }
    double fid = (moved > 0) ? (double)agree / (double)moved : 1.0;
    num(r, "lr", lr); num(r, "groups", aud); num(r, "moved", (double)moved);
    num(r, "fidelity", fid); num(r, "worst_group_fidelity", worst); num(r, "fails", bad);
    r.status = (fid >= 0.98 && bad == 0) ? ST_PASS : ((fid >= 0.90) ? ST_WARN : ST_FAIL);
    if (r.status == ST_FAIL) r.fail = 3;
    char buf[224];
    std::snprintf(buf, sizeof(buf), "lr=%.3g fid=%.4f (%ld/%ld searah), worst=%.4f (%s), %d grup gagal",
                  (double)lr, fid, agree, moved, worst, wname.c_str(), bad);
    r.detail = buf;
    if (r.status != ST_PASS) {
        std::string f = std::string("V-fid[") + tag + "]: arah langkah nyata menyimpang dari gradien beku; contoh: ";
        for (size_t i = 0; i < fails.size(); i++) { if (i) f += ", "; f += fails[i]; }
        g_rep.findings.push_back(f);
    }
    finish(r, t);
}

// [T10] V.fid pada L=1 hanya mengukur kesetiaan arah optimizer SATU langkah.
// Fenomena "token berikutnya melihat bobot yang sudah digeser" butuh L>1.
// Di sini diukur MAGNITUDO drift bobot dalam satu backward vs panjang L.
static void v_fidelity_drift() {
    const int Ls[3] = { 1, std::max(2, MAXLEN / 2), MAXLEN };
    double base = 0.0;
    for (int i = 0; i < 3; i++) {
        double t = elapsed();
        char id[40]; std::snprintf(id, sizeof(id), "V.drift.L%d", Ls[i]);
        TestResult r = mk(id, "within-backward weight drift vs L");
        setup_fallback(); reinit_model(); reset_optimizer();
        Sample s = make_probe_sample(distinct_ids(Ls[i]));
        std::vector<ParamMove> M = participation_probe(s, 1, LR_INITIAL);
        double num_sum = 0.0; int cnt = 0;
        for (size_t k = 0; k < M.size(); k++) {
            if (M[k].changed == 0) continue;
            num_sum += M[k].rel_move; cnt++;
        }
        double drift = cnt ? num_sum / cnt : 0.0;
        if (i == 0) base = drift;
        double ratio = (base > 1e-12) ? drift / base : 0.0;
        num(r, "L", Ls[i]); num(r, "groups_moved", cnt);
        num(r, "mean_rel_drift", drift);
        num(r, "drift_over_L1", ratio);
        num(r, "expected_if_per_token", (double)Ls[i]);
        bool grows = (i > 0 && ratio > 1.5);
        r.status = grows ? ST_WARN : ST_PASS;
        char buf[192];
        std::snprintf(buf, sizeof(buf), "drift=%.3g rasio_vs_L1=%.2f (per-token memprediksi %d)",
                      drift, ratio, Ls[i]);
        r.detail = buf;
        if (grows)
            g_rep.findings.push_back("V-drift: mutasi bobot di dalam backward tumbuh dengan L -> token berikutnya melihat bobot tergeser (konfirmasi per-token update).");
        finish(r, t);
    }
}

static void v_fidelity_suite() {
    v_fidelity_one(1e-12f, "frozen");
    v_fidelity_one(LR_INITIAL, "nominal");
    v_fidelity_one(LR_INITIAL * 100.0f, "x100");
}

// V.det — determinisme LINTASAN (2 ulang penuh, bit-identik)
static void v_determinism() {
    double t = elapsed();
    TestResult r = mk("V.det", "trajectory determinism (2 full runs)");
    setup_fallback();
    std::vector<std::vector<float> > snap(2);
    for (int run = 0; run < 2; run++) {
        reinit_model(); reset_optimizer();
        TrainCfg C; C.max_epochs = 3; C.max_samples = 8;
        C.target = 1.01f; C.window_metric = true;
        train_mirror(C);
        std::vector<ParamRef> inv = param_inventory();
        for (size_t i = 0; i < inv.size(); i++)
            snap[run].insert(snap[run].end(), inv[i].p->begin(), inv[i].p->end());
    }
    long nd = 0; double md = 0;
    if (snap[0].size() != snap[1].size()) nd = 1;
    size_t n = std::min(snap[0].size(), snap[1].size());
    for (size_t i = 0; i < n; i++) {
        if (snap[0][i] != snap[1][i]) nd++;
        md = std::max(md, (double)std::fabs(snap[0][i] - snap[1][i]));
    }
    num(r, "params_compared", (double)n);
    num(r, "bit_diff", (double)nd); num(r, "max_abs_diff", md);
    r.status = (nd == 0) ? ST_PASS : ST_FAIL;
    if (nd) {
        r.fail = 1; g_violations.push_back("det/trajectory");
        g_rep.findings.push_back("V-det: lintasan latih TIDAK deterministik pada seed identik.");
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%zu parameter, bit_diff=%ld", n, nd);
    r.detail = buf;
    finish(r, t);
}

// V.init — nilai init vs batas optimizer, per head (menutup anomali at_clip)
static void v_init_contract() {
    double t = elapsed();
    TestResult r = mk("V.init", "init value vs optimizer bound");
    setup_fallback(); reinit_model(); reset_optimizer();
    // [T16] per SKALA: audit init vs batas pada beberapa lebar valid
    {
        const int ds[3] = { 32, 64, DIM };
        for (int i = 0; i < 3; i++) {
            int d = ds[i], h = std::max(1, d / 16);
            if (d % h != 0 || (d / h) % 2 != 0) h = 2;
            if (!scale_valid(d, h, N_BLOCKS, std::max(8, 4 * d))) continue;
            reinit_scaled(d, h, N_BLOCKS, std::max(8, 4 * d));
            reset_optimizer();
            int ov = (int)init_clip_audit().size();
            char key[40]; std::snprintf(key, sizeof(key), "scale_d%d_over", d);
            num(r, key, ov);
        }
        reinit_model(); reset_optimizer();
    }
    std::vector<InitClipRow> mo = init_clip_audit(); 
    int over_model = (int)mo.size();
    const int hs[3] = { 4, 8, 16 };
    int tot_over = 0, tot_head = 0;
    std::string worst;
    for (int i = 0; i < 3; i++) {
        std::vector<InitClipRow> rows = forget_init_audit(hs[i]);
        int ov = 0; double mx = 0; int mh = -1;
        for (size_t k = 0; k < rows.size(); k++) {
            tot_head++;
            if (rows[k].over) {
                ov++; tot_over++;
                if (rows[k].value > mx) { mx = rows[k].value; mh = (int)k; }
            }
        }
        char key[40];
        std::snprintf(key, sizeof(key), "heads%d_over", hs[i]); num(r, key, ov);
        std::snprintf(key, sizeof(key), "heads%d_frac", hs[i]); num(r, key, (double)ov / hs[i]);
        if (ov) {
            char b[128];
            std::snprintf(b, sizeof(b), "heads=%d: %d/%d head b_f>%g (max %.3f @h%d); ",
                          hs[i], ov, hs[i], (double)MODERN_WEIGHT_CLIP, mx, mh);
            worst += b;
        }
    }
    num(r, "model_params_over_bound", over_model);
    num(r, "forget_heads_over_total", tot_over);
    double frac = (tot_head > 0) ? (double)tot_over / tot_head : 0.0;
    r.status = (tot_over == 0 && over_model == 0) ? ST_PASS : (frac > 0.25 ? ST_FAIL : ST_WARN);
    if (r.status == ST_FAIL) r.fail = 1;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "model_over=%d, forget_heads_over=%d/%d", over_model, tot_over, tot_head);
    r.detail = buf;
    if (tot_over || over_model) {
        g_violations.push_back("init/clip");
        g_rep.findings.push_back("V-init: " + worst + "model_params_over=" + std::to_string((long long)over_model));
        // sebut NAMA tensor yang mentok (anomali §15.2)
        std::string nm = "V-init nama tensor di luar batas: ";
        for (size_t i = 0; i < mo.size() && i < 8; i++) {
            if (i) nm += ", ";
            nm += mo[i].name + "[" + std::to_string((long long)mo[i].index) + "]";
        }
        if (!mo.empty()) g_rep.findings.push_back(nm);
    }
    finish(r, t);
}

// V.tail — independensi ekor pada TIGA panjang
static void v_tail_multi() {
    const int Ls[3] = { 1, std::max(1, MAXLEN / 2), std::max(1, MAXLEN - 1) };
    for (int i = 0; i < 3; i++) {
        double t = elapsed();
        char id[32]; std::snprintf(id, sizeof(id), "V.tail.L%d", Ls[i]);
        TestResult r = mk(id, "tail independence (multi-L)");
        setup_fallback(); reinit_model(); reset_optimizer();
        Sample s = make_probe_sample(distinct_ids(Ls[i]));
        double d = tail_independence(s, 900u + (unsigned)i);
        num(r, "L", Ls[i]); num(r, "max_logit_delta", d);
        bool bad = d > 1e-6;
        r.status = bad ? ST_FAIL : ST_PASS;
        if (bad) {
            r.fail = 1;
            g_violations.push_back(std::string("tail/L") + std::to_string((long long)Ls[i]));
            g_rep.findings.push_back("V-tail: isi di luar prefix mengubah logit pada L=" + std::to_string((long long)Ls[i]));
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "L=%d delta=%.3g", Ls[i], d);
        r.detail = buf;
        finish(r, t);
    }
}

