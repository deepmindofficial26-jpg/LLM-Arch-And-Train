// =============================================================================
//  §S2 — RUNG SATU-FAKTOR, TRANSFER LR, GRID PRAKIRAAN  [STE-3 Langkah 6]
// =============================================================================
struct Rung2 {
    std::string name; int d, h, nb, fd, L; long ncore;
    double fd_rel, ms_fwd, alloc_fwd, attn_first, attn_last, rms_growth, step_ratio;
    bool ok;
    Rung2() : d(0),h(0),nb(0),fd(0),L(0),ncore(0),fd_rel(-1),ms_fwd(0),alloc_fwd(0),
              attn_first(0),attn_last(0),rms_growth(0),step_ratio(0),ok(false) {}
};
static std::vector<Rung2> g_rungs2;

static void level_rungs_extra() {
    ForceScope fs; EnvScope ev(3);
    g_rungs2.clear();
    struct R2 { const char* name; int d, h, nb, fd; };
    const R2 rd[7] = {  
        { "S6_d32",     32,  2, N_BLOCKS, 256 },
        { "S10_ref",   DIM, GQA_HEADS, N_BLOCKS, FFN_DIM },
        { "S7_nb2",     DIM, GQA_HEADS, 2, FFN_DIM },
        { "S8_fd128",   DIM, GQA_HEADS, N_BLOCKS, 128 },
        { "H0_hd16",    64,  4, N_BLOCKS, 256 },
        { "H1_hd32",    64,  2, N_BLOCKS, 256 },
        { "H2_hd8",     64,  8, N_BLOCKS, 256 }
    };
    const int L = std::min(MAXLEN, 12);
    for (int k = 0; k < 7; k++) {  
        double t = elapsed();
        TestResult r = mk(std::string("S.") + rd[k].name, "one-factor / head_dim rung");
        if (!scale_valid(rd[k].d, rd[k].h, rd[k].nb, rd[k].fd)) {
            r.status = ST_SKIP; r.detail = "kombinasi tidak valid untuk config ini";
            finish(r, t); continue;
        }
        setup_fallback();
        reinit_scaled(rd[k].d, rd[k].h, rd[k].nb, rd[k].fd);
        reset_optimizer();
        Rung2 w; w.name = rd[k].name; w.d = rd[k].d; w.h = rd[k].h;
        w.nb = rd[k].nb; w.fd = rd[k].fd; w.L = L;
        w.ncore = (long)core_param_count();
        Sample s = make_probe_sample(distinct_ids(L));
        w.fd_rel = ladder_fd(L, 2, 8);
        double fm = 0, ac = 0; const int RP = g_quick ? 4 : 10;
        for (int i = 0; i < RP; i++) { PerfSample p = perf_forward(s); fm += p.ms; ac += (double)p.alloc_calls; }
        w.ms_fwd = fm / RP; w.alloc_fwd = ac / RP;
        w.step_ratio = ladder_step_ratio(s, LR_INITIAL);
        ModelProbe P = probe_model(s, false);
        if (!P.blocks.empty()) {
            w.attn_first = P.blocks.front().attn_ratio;
            w.attn_last  = P.blocks.back().attn_ratio;
            if (P.blocks.front().rms_in > 1e-12)
                w.rms_growth = P.blocks.back().rms_out / P.blocks.front().rms_in;
        }
        w.ok = true;
        num(r, "d", w.d); num(r, "heads", w.h); num(r, "nb", w.nb); num(r, "fd", w.fd);
        num(r, "head_dim", w.d / w.h); num(r, "L", L);
        num(r, "N_core", (double)w.ncore);
        num(r, "grad_max_rel", w.fd_rel);
        num(r, "ms_per_fwd", w.ms_fwd); num(r, "alloc_per_fwd", w.alloc_fwd);
        num(r, "step_ratio", w.step_ratio);
        num(r, "attn_first", w.attn_first); num(r, "attn_last", w.attn_last);
        num(r, "rms_growth", w.rms_growth);
        bool bad = (w.fd_rel > FD_TOL);
        if (bad)                      { r.status = ST_FAIL; r.fail = 3; }
        else if (w.rms_growth > 10.0) { r.status = ST_FAIL; r.fail = 1;
            g_rep.findings.push_back("S-rung: rms_growth >10x -> bahaya presisi float32 pada kedalaman ini."); }
        else if (w.rms_growth > 3.0)  { r.status = ST_WARN; }
        else                          { r.status = ST_PASS; }
        char buf[224];
        std::snprintf(buf, sizeof(buf), "d%d/h%d/hd%d/nb%d/fd%d N=%ld rel=%.4g fwd=%.2fms rms=%.2f",
                      w.d, w.h, w.d/w.h, w.nb, w.fd, w.ncore, w.fd_rel, w.ms_fwd, w.rms_growth);
        r.detail = buf;
        g_rungs2.push_back(w);
        finish(r, t);
    }
    // eksponen biaya per dimensi (K4: rasio, satu faktor)
    double t = elapsed();
    TestResult r = mk("S.exp", "cost exponents per dimension");
    int i0=-1,i1=-1,i2=-1,i3=-1,i4=-1,i5=-1,i6=-1;
    for (size_t i = 0; i < g_rungs2.size(); i++) {
        if (g_rungs2[i].name == "S6_d32")   i0 = (int)i;
        if (g_rungs2[i].name == "S7_nb2")   i1 = (int)i;
        if (g_rungs2[i].name == "S8_fd128") i2 = (int)i;
        if (g_rungs2[i].name == "H0_hd16")  i3 = (int)i;
        if (g_rungs2[i].name == "H1_hd32")  i4 = (int)i;
        if (g_rungs2[i].name == "H2_hd8")   i5 = (int)i;
        if (g_rungs2[i].name == "S10_ref")  i6 = (int)i;
    }
    int measured = 0;
    if (i3>=0 && i0>=0 && g_rungs2[i3].ms_fwd>1e-9) {
        double ratio = g_rungs2[i0].ms_fwd / g_rungs2[i3].ms_fwd;
        num(r, "fwd_ratio_d32_over_d64", ratio); measured++;
    }
    if (i1>=0) { num(r, "fwd_ms_nb2", g_rungs2[i1].ms_fwd); measured++; }
    if (i2>=0) { num(r, "fwd_ms_fd128", g_rungs2[i2].ms_fwd); measured++; }
    if (i3>=0 && i4>=0 && i5>=0) {
        num(r, "hd16_ms", g_rungs2[i3].ms_fwd);
        num(r, "hd32_ms", g_rungs2[i4].ms_fwd);
        num(r, "hd8_ms",  g_rungs2[i5].ms_fwd);
        num(r, "hd16_attn_last", g_rungs2[i3].attn_last);
        num(r, "hd32_attn_last", g_rungs2[i4].attn_last);
        num(r, "hd8_attn_last",  g_rungs2[i5].attn_last);
        measured++;
    }
    // [T3] Eksponen DIHITUNG (log-log), bukan sekadar rasio mentah.
    int nexp = 0;
    if (i0 >= 0 && i3 >= 0) {
        std::vector<double> xv, yv;
        xv.push_back(32.0); xv.push_back(64.0);
        yv.push_back(g_rungs2[i0].ms_fwd); yv.push_back(g_rungs2[i3].ms_fwd);
        PowerFit F = fit_power(xv, yv);
        if (F.ok) { num(r, "exp_width_headfixed16", F.b); num(r, "exp_width_r2", F.r2); nexp++; }
    }
    if (i1 >= 0 && i6 >= 0) {
        std::vector<double> xv, yv;
        xv.push_back(2.0); xv.push_back((double)N_BLOCKS);
        yv.push_back(g_rungs2[i1].ms_fwd); yv.push_back(g_rungs2[i6].ms_fwd);
        PowerFit F = fit_power(xv, yv);
        if (F.ok) { num(r, "exp_depth_nb", F.b); num(r, "exp_depth_r2", F.r2); nexp++; }
    }
    if (i2 >= 0 && i6 >= 0 && FFN_DIM > 128) {
        std::vector<double> xv, yv;
        xv.push_back(128.0); xv.push_back((double)FFN_DIM);
        yv.push_back(g_rungs2[i2].ms_fwd); yv.push_back(g_rungs2[i6].ms_fwd);
        PowerFit F = fit_power(xv, yv);
        if (F.ok) { num(r, "exp_ffn_fd", F.b); num(r, "exp_ffn_r2", F.r2); nexp++; }
    }
    if (i3 >= 0 && i4 >= 0 && i5 >= 0) {
        std::vector<double> xv, yv;
        xv.push_back(8.0);  yv.push_back(g_rungs2[i5].ms_fwd);
        xv.push_back(16.0); yv.push_back(g_rungs2[i3].ms_fwd);
        xv.push_back(32.0); yv.push_back(g_rungs2[i4].ms_fwd);
        PowerFit F = fit_power(xv, yv);
        if (F.ok) { num(r, "exp_head_dim", F.b); num(r, "exp_head_dim_r2", F.r2); nexp++; }
    }
    num(r, "exponents_fitted", nexp);
    num(r, "exp_points_width", 2.0);      // 2 titik -> interval TIDAK bermakna
    num(r, "exp_points_depth", 2.0);
    num(r, "exp_points_ffn", 2.0);
    num(r, "exp_points_head_dim", 3.0);   // 3 titik -> interval bermakna
    num(r, "pairs_measured", measured);
    r.status = (nexp >= 3) ? ST_PASS : ((nexp >= 1) ? ST_WARN : ST_FAIL);
    if (nexp == 0) r.fail = 3;
    {
        char eb[192];
        std::snprintf(eb, sizeof(eb), "%d eksponen ter-fit (log-log); width pada head_dim tetap=16, fd tetap=256", nexp);
        r.detail = eb;
    }
    finish(r, t);
    reinit_model(); reset_optimizer();
}

// ---- Transfer LR: ukur lr* per rung, fit gamma, verifikasi prediksi --------
struct LrStar { double d, lr, ce; bool ok; };
static std::vector<LrStar> g_lrstar;

static double sweep_best_lr(int d, int h, int nb, int fd, int words,
                            const std::vector<std::vector<std::string> >& corp,
                            double& best_ce) {
    const double mult[4] = { 0.5, 1.0, 2.0, 4.0 };
    double bl = LR_INITIAL; best_ce = 1e300;
    for (int i = 0; i < 4; i++) {
        setup_split(corp, 0.8);
        reinit_scaled(d, h, nb, fd); reset_optimizer();
        ConvCfg C;
        C.max_samples = 16; C.eval_every = 1; C.eval_cap = 32;
        C.lr_mult = (float)mult[i]; C.patience = 3;
        C.hard_epoch_cap = 0; C.use_holdout = true;   // [T22] berhenti oleh patience
        ConvOut O = train_to_convergence(C);
        ValMetrics M = g_evalset.empty() ? val_ce_train(32) : val_ce_holdout(32);
        if (O.healthy && M.finite && M.ce_win < best_ce) { best_ce = M.ce_win; bl = LR_INITIAL * mult[i]; }
    }
    return bl;
}

static void level_lr_transfer() {
    ForceScope fs; EnvScope ev(3);
    double t = elapsed();
    TestResult r = mk("S.lr", "LR transfer exponent (muP substitute)");
    g_lrstar.clear();
    // L DIKUNCI: words = MAXLEN -> 1 sampel per kalimat, panjang selalu MAXLEN
    std::vector<std::vector<std::string> > corp =
        gen_structured(160, MAXLEN, 3, 0, 7331).sentences;
    const int ds[3] = { 32, 48, 64 };
    std::vector<double> xv, yv;
    for (int i = 0; i < 3; i++) {
        int d = ds[i], h = std::max(1, d / 16);
        if (d % h != 0 || (d / h) % 2 != 0) h = 2;
        if (!scale_valid(d, h, 4, std::max(8, 4 * d))) continue;
        double ce = 0;
        double lr = sweep_best_lr(d, h, 4, std::max(8, 4 * d), MAXLEN, corp, ce);
        LrStar S; S.d = d; S.lr = lr; S.ce = ce; S.ok = true;
        g_lrstar.push_back(S);
        xv.push_back((double)d); yv.push_back(lr);
        char key[40];
        std::snprintf(key, sizeof(key), "lrstar_d%d", d); num(r, key, lr);
        std::snprintf(key, sizeof(key), "ce_d%d", d);     num(r, key, ce);
    }
    PowerFit F = fit_power(xv, yv);
    double gamma = F.ok ? -F.b : 0.0;
    num(r, "points", (double)xv.size());
    num(r, "gamma", gamma); num(r, "r2", F.r2);
    num(r, "gamma_lo", -F.b_hi); num(r, "gamma_hi", -F.b_lo);
    bool verified = false; double pred = 0, meas = 0; double ce_verify = 0.0;
    if (F.ok && xv.size() >= 3 && scale_valid(DIM, GQA_HEADS, N_BLOCKS, FFN_DIM)) {
        pred = F.a * std::pow((double)DIM, F.b);
        meas = sweep_best_lr(DIM, GQA_HEADS, N_BLOCKS, FFN_DIM, MAXLEN, corp, ce_verify);
        num(r, "lr_pred_config", pred); num(r, "lr_meas_config", meas);
        double fac = (meas > 0 && pred > 0) ? std::max(pred/meas, meas/pred) : 0.0;
        num(r, "transfer_factor", fac);
        verified = (fac > 0.0 && fac <= 1.5);
        num(r, "transfer_verified", verified ? 1 : 0);
    }
    const char* mode = (gamma >= 0.75) ? "muP-like" : ((gamma >= 0.3) ? "SP-like" : "NTP-like");
    r.status = (F.ok && F.r2 >= 0.70) ? ST_PASS : ST_WARN;
    char buf[224];
    std::snprintf(buf, sizeof(buf), "gamma=%.3f (%s) R2=%.3f, verifikasi=%s",
                  gamma, mode, F.r2, verified ? "YA" : "tidak");
    r.detail = buf;
    if (F.ok && F.r2 >= 0.70)
        g_rep.findings.push_back(std::string("S-lr: eksponen transfer lr* ~ d^-gamma, gamma=") +
                                 std::to_string(gamma) + " (" + mode + "). Ini pengganti muP yang jujur, bukan muP sejati.");
    else
        g_rep.findings.push_back("S-lr: R2 fit transfer rendah -> aturan transfer LR BELUM teridentifikasi; jangan menyalin LR antar skala.");
    finish(r, t);
    reinit_model(); reset_optimizer();
}

// ---- Grid prakiraan: konvergensi + hukum skala + emergence + kebutuhan data
static void level_forecast() {
    if (!g_forecast) return;                 // run terpisah: --forecast
    ForceScope fs; EnvScope ev(3);
    const int dsz[3] = { 32, 48, 64 };
    const int nsent[3] = { 320, 1280, 5120 };   // [T21] ~4k/16k/64k token unik (split 0.8)
    std::vector<double> Nv, Dv, Lv, Pv, Av;
    std::vector<double> Ng, Dg;   // [T8] sumbu terpisah untuk uji emergence
    std::vector<std::string> cellname;
    std::vector<int> cepoch; std::vector<int> cconv;
    double E = 0.0; long ectx = 0, etok = 0;
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            double t = elapsed();
            char id[48]; std::snprintf(id, sizeof(id), "S.grid.d%d.n%d", dsz[a], nsent[b]);
            TestResult r = mk(id, "forecast cell (trained to convergence)");
            int d = dsz[a], h = std::max(1, d / 16);
            if (d % h != 0 || (d / h) % 2 != 0) h = 2;
            int fd = std::max(8, 4 * d);
            if (!scale_valid(d, h, 4, fd)) {
                r.status = ST_SKIP; r.detail = "skala tidak valid"; finish(r, t); continue;
            }
            StructuredCorpus SC = gen_structured(nsent[b], MAXLEN, 3, 0, 9100 + b);
            setup_split(SC.sentences, 0.8);
            reinit_scaled(d, h, 4, fd); reset_optimizer();
            OracleInfo OI = oracle_entropy_k(g_dataset, 3);
            double E_analytic = structured_oracle_entropy(SC);   // [T20] floor analitik
            num(r, "E_analytic", E_analytic);
            num(r, "E_empirical_3gram", OI.entropy);
            num(r, "D_unique_tokens", (double)g_dataset.size() * MAXLEN);
            if (OI.tokens > etok) { E = E_analytic; ectx = OI.contexts; etok = OI.tokens; }
            ConvCfg C;
            C.max_samples = 192; C.eval_every = 1; C.eval_cap = 32;  
            C.lr_mult = 1.0f; C.patience = 4; C.hard_epoch_cap = 0;
            C.use_holdout = true;
            ConvOut O = train_to_convergence(C);
            ValMetrics M = g_evalset.empty() ? val_ce_train(32) : val_ce_holdout(32);
            long N = (long)core_param_count();
            num(r, "d", d); num(r, "heads", h); num(r, "fd", fd);
            num(r, "N_core", (double)N);
            num(r, "D_tokens", (double)O.tokens_seen);
            num(r, "val_ce", M.ce_win); num(r, "val_ppl", M.ppl_win);
            num(r, "p_target", M.p_win); num(r, "acc_window", M.acc_win);
            num(r, "val_tokens", (double)M.tok_win);
            num(r, "epochs", O.epochs); num(r, "converged", O.converged ? 1 : 0);
            num(r, "oracle_E", OI.entropy); num(r, "oracle_k", OI.k);
            num(r, "D_over_N", (N > 0) ? (double)O.tokens_seen / (double)N : 0.0);
            r.status = (O.healthy && O.converged) ? ST_PASS : ST_WARN;
            char buf[224];
            std::snprintf(buf, sizeof(buf), "N=%ld D=%ld ce=%.4f ppl=%.2f acc=%.3f ep=%d %s",
                          N, O.tokens_seen, M.ce_win, M.ppl_win, M.acc_win, O.epochs,
                          O.converged ? "CONVERGED" : "belum konvergen");
            r.detail = buf;
            if (O.healthy && O.converged && M.finite && O.tokens_seen > 0) {
                Ng.push_back((double)N); Dg.push_back((double)OI.tokens);
                Nv.push_back((double)N); Dv.push_back((double)O.tokens_seen);
                Lv.push_back(M.ce_win); Pv.push_back(M.p_win); Av.push_back(M.acc_win);
                cellname.push_back(id); cepoch.push_back(O.epochs); cconv.push_back(O.converged?1:0);
            }
            if (!O.converged)
                g_rep.findings.push_back(std::string("S-grid: sel ") + id + " belum konvergen -> tidak dipakai untuk fit.");
            finish(r, t);
        }
    }
    // fit hukum + proyeksi + emergence + kebutuhan data
    double t = elapsed();
    TestResult r = mk("S.law", "scaling law fit + projection + emergence");
    LawFit F = fit_law(Nv, Dv, Lv, E);
    num(r, "cells", (double)Nv.size());
    num(r, "E_oracle", E); num(r, "oracle_contexts", (double)ectx); num(r, "oracle_tokens", (double)etok);
    num(r, "A", F.A); num(r, "alpha", F.alpha); num(r, "B", F.B); num(r, "beta", F.beta);
    num(r, "r2", F.r2); num(r, "rmse", F.rmse);
    num(r, "alpha_lo", F.alpha_lo); num(r, "alpha_hi", F.alpha_hi);
    num(r, "beta_lo", F.beta_lo);   num(r, "beta_hi", F.beta_hi);
    setup_for_stress(); reinit_model(); reset_optimizer();
    double Ncfg = (double)core_param_count();
    double Dmax = 0; for (size_t i = 0; i < Dv.size(); i++) Dmax = std::max(Dmax, Dv[i]);
    num(r, "N_config", Ncfg); num(r, "D_max_measured", Dmax);
    bool allow = (F.ok && F.r2 >= 0.90);
    bool wide  = (F.ok && F.r2 >= 0.70 && F.r2 < 0.90);
    if (F.ok && Dmax > 0) {
        double Dproj = std::min(Dmax * 10.0, Dmax * 10.0);   // <= 1 dekade
        double pr = law_predict(F, Ncfg, Dproj);
        num(r, "proj_D", Dproj);
        num(r, "proj_ce", pr);
        num(r, "proj_ppl", std::exp(pr));
        num(r, "projection_allowed", allow ? 1 : 0);
        num(r, "projection_wide_ci", wide ? 1 : 0);
        double lo = F.E + F.A*std::pow(Ncfg, -F.alpha_hi) + F.B*std::pow(Dproj, -F.beta_hi);
        double hi = F.E + F.A*std::pow(Ncfg, -F.alpha_lo) + F.B*std::pow(Dproj, -F.beta_lo);
        num(r, "proj_ce_lo", std::min(lo,hi)); num(r, "proj_ce_hi", std::max(lo,hi));
    }
    // emergence: lompatan acc tanpa lutut ce = artefak metrik
    int jumps = 0, artifacts = 0, pairs = 0;
    for (size_t i = 0; i < Av.size(); i++) {
        for (size_t j = 0; j < Av.size(); j++) {
            if (i == j) continue;
            bool same_N = (std::fabs(Ng[i] - Ng[j]) < 1e-9);
            bool same_D = (std::fabs(Dg[i] - Dg[j]) < 1e-9);
            if (!same_N && !same_D) continue;      // hanya satu sumbu yang berubah
            if (same_N && Dg[j] <= Dg[i]) continue;
            if (same_D && Ng[j] <= Ng[i]) continue;
            pairs++;
            double da = Av[j] - Av[i];
            double dc = Lv[i] - Lv[j];
            if (da > 0.10) { jumps++; if (dc < 0.05) artifacts++; }
        }
    }
    num(r, "axis_pairs", pairs);
    num(r, "acc_jumps", jumps); num(r, "jumps_without_ce_knee", artifacts);
    num(r, "emergence_artifact", (jumps > 0 && artifacts == jumps) ? 1 : 0);
    // kebutuhan data
    DataRequirement DR = data_requirement(Ncfg, Dmax);
    num(r, "D_need_20N", DR.D_need); num(r, "D_have", DR.D_have);
    num(r, "D_ratio", DR.ratio); num(r, "max_identifiable_N", (double)DR.max_identifiable_N);
    r.status = allow ? ST_PASS : (wide ? ST_WARN : ST_FAIL);
    if (DR.ratio >= 1.0)      num(r, "D_over_N_band", 2.0);
    else if (DR.ratio >= 0.1) { num(r, "D_over_N_band", 1.0); if (r.status == ST_PASS) r.status = ST_WARN; }
    else                      num(r, "D_over_N_band", 0.0);
    if (!F.ok) r.fail = 1;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "alpha=%.2f beta=%.2f R2=%.3f | D/N=%.3g | proyeksi %s",
                  F.alpha, F.beta, F.r2, DR.ratio,
                  allow ? "DIIZINKAN" : (wide ? "CI lebar saja" : "DITOLAK"));
    r.detail = buf;
    if (!allow)
        g_rep.findings.push_back("S-law: R2 < 0.90 -> proyeksi ke skala besar TIDAK boleh dipakai sebagai angka tunggal.");
    if (DR.ratio < 0.1)
        g_rep.findings.push_back("S-law: D/N < 0.1 -> suku kapasitas TIDAK teridentifikasi. Kurva datar berarti data-starved, BUKAN architecture-limited.");
    if (jumps > 0 && artifacts == jumps)
        g_rep.findings.push_back("S-law: lompatan akurasi tanpa lutut CE -> artefak metrik argmax, bukan kemampuan baru.");
    // artefak grid
    FILE* f = std::fopen(sp("forecast_grid.json").c_str(), "w");
    if (f) {
        std::fprintf(f, "{\n  \"E\": %.8f,\n  \"cells\": [\n", E);
        for (size_t i = 0; i < Nv.size(); i++)
            std::fprintf(f, "    {\"id\":\"%s\",\"N\":%.0f,\"D\":%.0f,\"ce\":%.8f,\"p\":%.8f,\"acc\":%.8f,\"epochs\":%d,\"converged\":%d}%s\n",
                         cellname[i].c_str(), Nv[i], Dv[i], Lv[i], Pv[i], Av[i],
                         cepoch[i], cconv[i], (i+1<Nv.size())?",":"");
        std::fprintf(f, "  ]\n}\n");
        std::fclose(f);
    }
    finish(r, t);
    // [T7] Verifikasi proyeksi pada F6 = config, korpus BERSTRUKTUR (bukan data nyata)
    {
        double tv = elapsed();
        TestResult rv = mk("S.verify", "F6 structured verification of law projection");
        StructuredCorpus SC = gen_structured(1280, MAXLEN, 3, 0, 9101);
        setup_split(SC.sentences, 0.8);
        reinit_model(); reset_optimizer();
        ConvCfg C;
        C.max_samples = 192; C.eval_every = 1; C.eval_cap = 32;
        C.lr_mult = 1.0f; C.patience = 4; C.hard_epoch_cap = 0; C.use_holdout = true;
        ConvOut O = train_to_convergence(C);
        ValMetrics M = g_evalset.empty() ? val_ce_train(32) : val_ce_holdout(32);
        double Nmeas = (double)core_param_count();
        double Dmeas = (double)O.tokens_seen;
        double pred  = law_predict(F, Nmeas, Dmeas);
        num(rv, "N_measured", Nmeas); num(rv, "D_measured", Dmeas);
        num(rv, "ce_measured", M.ce_win); num(rv, "ce_predicted", pred);
        num(rv, "abs_error", std::fabs(M.ce_win - pred));
        double fac = (pred > 1e-9 && M.ce_win > 1e-9)
                   ? std::max(pred / M.ce_win, M.ce_win / pred) : 0.0;
        num(rv, "factor_error", fac);
        num(rv, "converged", O.converged ? 1 : 0);
        bool verified = (O.converged && F.ok && fac > 0.0 && fac <= 1.5);
        num(rv, "projection_verified", verified ? 1 : 0);
        rv.status = verified ? ST_PASS : ST_WARN;
        char vb[224];
        std::snprintf(vb, sizeof(vb), "mis=%.4f prediksi=%.4f faktor=%.2f %s",
                      M.ce_win, pred, fac, verified ? "TERVERIFIKASI" : "belum terverifikasi");
        rv.detail = vb;
        if (!verified)
            g_rep.findings.push_back("S-verify: proyeksi hukum skala BELUM tervalidasi pada F6 -> angka proyeksi tetap hipotesis.");
        finish(rv, tv);
    }
    // checkpoint data NYATA (bukan sumber fit)
    double t2 = elapsed();
    TestResult r2 = mk("S.real", "real-data checkpoint vs structured prediction");
    std::vector<std::vector<std::string> > real = read_dataset_folder();
    if (real.size() >= 4) {
        setup_split(real, 0.8);
        reinit_model(); reset_optimizer();
        long uniq = 0;
        for (size_t i = 0; i < g_sentences.size(); i++) uniq += (long)g_sentences[i].size();
        ConvCfg C; C.max_samples = 64; C.eval_every = 2; C.eval_cap = 48;
        C.patience = 5; C.hard_epoch_cap = 0; C.use_holdout = true;
        ConvOut O = train_to_convergence(C);
        ValMetrics M = g_evalset.empty() ? val_ce_train(48) : val_ce_holdout(48);
        num(r2, "real_sentences", (double)g_sentences.size());
        num(r2, "real_unique_tokens", (double)uniq);
        num(r2, "val_ce", M.ce_win); num(r2, "val_ppl", M.ppl_win);
        num(r2, "acc_window", M.acc_win);
        num(r2, "epochs", O.epochs); num(r2, "converged", O.converged ? 1 : 0);
        DataRequirement D2 = data_requirement(Ncfg, (double)uniq);
        {
            double pred_real = law_predict(F, (double)core_param_count(), (double)uniq);
            num(r2, "ce_predicted_from_structured", pred_real);
            num(r2, "ce_measured_real", M.ce_win);
            num(r2, "abs_delta", std::fabs(M.ce_win - pred_real));
            num(r2, "law_ok", F.ok ? 1 : 0);
            if (F.ok)
                g_rep.findings.push_back("S-real: delta CE nyata vs prediksi korpus berstruktur = " +
                                         std::to_string(std::fabs(M.ce_win - pred_real)) +
                                         " (korpus berstruktur bukan bahasa alami; delta besar wajar).");
        }
        num(r2, "D_over_N", D2.ratio);
        
        num(r2, "sentences_needed_for_20N", D2.D_need / std::max(1.0, (double)MAXLEN));
        r2.status = ST_PASS;
        char b2[224];
        std::snprintf(b2, sizeof(b2), "ce=%.4f acc=%.3f ep=%d; D/N=%.3g (checkpoint, BUKAN fit)",
                      M.ce_win, M.acc_win, O.epochs, D2.ratio);
        r2.detail = b2;
        g_rep.findings.push_back("S-real: data nyata hanya checkpoint. Untuk mengidentifikasi kapasitas pada N config dibutuhkan ~" +
                                 std::to_string((long long)(D2.D_need / std::max(1.0,(double)MAXLEN))) + " kalimat.");
    } else {
        r2.status = ST_WARN;
        r2.detail = "data nyata < 4 kalimat -> checkpoint tidak bisa diukur";
    }
    finish(r2, t2);
    reinit_model(); reset_optimizer();
}

static void level_invariants() {
    ForceScope fs;
    g_violations.clear();

    v_directional(1, "L1");        // semua 215 grup eksak di sini
    v_directional(MAXLEN, "Lmax");
    // [K2] sumbu bobot x keadaan — bukan satu titik
    v_directional_cond(1, 0.01, 0,  "L1.w0.01");
    v_directional_cond(1, 10.0, 0,  "L1.w10");
    v_directional_cond(1, 1.0,  20, "L1.warm20");
    v_directional_cond(MAXLEN, 10.0, 0, "Lmax.w10");
    v_directional_cond(MAXLEN, 0.01, 0,  "Lmax.w0.01");
    v_directional_cond(1,      0.01, 20, "L1.w0.01.warm20");
    v_directional_cond(1,      10.0, 20, "L1.w10.warm20");
    v_directional_cond(MAXLEN, 1.0,  20, "Lmax.warm20");
    v_directional_cond(MAXLEN, 0.01, 20, "Lmax.w0.01.warm20");
    v_directional_cond(MAXLEN, 10.0, 20, "Lmax.w10.warm20");

    const bool on[5]  = { true,  true,  true,  true,  true  };
    const bool off[5] = { false, false, false, false, false };
    const int  Lp     = std::min(MAXLEN, 8);
    v_participation(on,   0, 6, Lp, "allon_fresh");
    v_participation(on,  20, 6, Lp, "allon_warm");
    v_participation(off,  0, 6, Lp, "legacy_fresh");
    v_participation(off, 20, 6, Lp, "legacy_warm");

    v_purity();
    v_causality();
    v_tail_multi();
    v_fidelity_suite();
    v_fidelity_drift();
    v_determinism();
    v_init_contract();
    v_summary();

    restore_kit_flags_from_config();
    reinit_model(); reset_optimizer();
}

