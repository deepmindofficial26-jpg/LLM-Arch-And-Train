// =============================================================================
//  §K L4 — TANGGA TARGET, P5/P6/P7, HEADROOM, KURVA
//  [A1] Semua sub-uji L4 kini memakai setup_for_stress() yang memuat dataset
//  nyata bila ada. stress_max_samples() membatasi agar budget tetap terjaga.
// =============================================================================
static void level4() {
    // Catat ukuran dataset nyata (informatif untuk JSON)
    {
        setup_for_stress();
        int n = dataset_size();
        long wins = 0;
        for (size_t i = 0; i < g_winflag.size(); i++) if (g_winflag[i]) wins++;
        char note[160];
        std::snprintf(note, sizeof(note),
                      "dataset nyata: %d kalimat, %d sampel, %ld jendela, V=%d | %s",
                      (int)g_sentences.size(), n, wins, (int)g_tokenizer.id2word.size(),
                      has_real_dataset() ? "pakai DATASET_DIR" : "fallback CORPUS");
        g_rep.findings.push_back(note);
    }

    // ---- P7: asimetri timestep Adam -----------------------------------------
    {
        double t = elapsed();
        TestResult r = mk("L4.P7", "Adam timestep asymmetry");
        setup_for_stress(); reinit_model(); reset_optimizer();
        Sample s = make_probe_sample(distinct_ids(6));
        const int N = 5;
        for (int i = 0; i < N; i++) train_one(s, 0.0f);
        int L = s.prefix_len;
        double emb = g_model.emb_b1t;
        double ln1 = g_model.blocks[0].ln1.b1t;
        double qp  = g_model.blocks[0].attn.q_proj.b1t;
        double ls  = g_model.blocks[0].b1t_ls;
        double fg  = g_model.blocks[0].attn.kit.forget.b1t;
        double sk  = g_model.blocks[0].attn.kit.sink_b1t;
        num(r, "embed_b1t", emb);
        num(r, "expected_once", std::pow(ADAM_BETA1, N));
        num(r, "ln1_b1t", ln1);
        num(r, "expected_L_times", std::pow(ADAM_BETA1, N * L));
        num(r, "qproj_b1t", qp);
        num(r, "layerscale_b1t", ls);
        num(r, "kit_forget_b1t", fg);
        num(r, "kit_sink_b1t", sk);
        double le = std::fabs(std::log(std::max(1e-30, ln1)));
        double ee = std::fabs(std::log(std::max(1e-30, emb)));
        num(r, "rate_ratio", le / std::max(1e-30, ee));
        bool asym = std::fabs(ln1 - emb) > 1e-6;
        r.status = asym ? ST_WARN : ST_PASS;
        r.detail = asym ? "grup per-token maju L kali lebih cepat dari grup per-sampel (P7)"
                        : "timestep sinkron";
        if (asym) g_rep.findings.push_back("P7: b1t/b2t tidak sinkron antar grup parameter (per-token vs per-sampel vs per-blok).");
        finish(r, t);
    }

    // ---- P5: gradien internal vs clipping output ----------------------------
    {
        double t = elapsed();
        TestResult r = mk("L4.P5", "internal grad vs output clip");
        setup_for_stress(); reinit_model(); reset_optimizer();
        Sample s = make_probe_sample(distinct_ids(std::min(8, MAXLEN)));
        reset_optimizer();
        train_one(s, 0.0f);
        const float omb = 1.0f - ADAM_BETA1;
        double max_internal = 0, sum_internal = 0;
        for (size_t b = 0; b < g_model.blocks.size(); b++) {
            TransformerBlock& B = g_model.blocks[b];
            double ga = 0, gf = 0;
            for (int d = 0; d < B.dim; d++) {
                double x1 = B.m_as[d] / omb, x2 = B.m_fs[d] / omb;
                ga += x1 * x1; gf += x2 * x2;
            }
            ga = std::sqrt(ga); gf = std::sqrt(gf);
            max_internal = std::max(max_internal, std::max(ga, gf));
            sum_internal += ga + gf;
        }
        num(r, "GRAD_CLIP", GRAD_CLIP);
        num(r, "max_internal_l2", max_internal);
        num(r, "sum_internal_l2", sum_internal);
        num(r, "ratio_vs_clip", max_internal / GRAD_CLIP);
        bool over = max_internal > GRAD_CLIP;
        r.status = over ? ST_WARN : ST_PASS;
        r.detail = over ? "gradien internal melampaui GRAD_CLIP: clipping hanya di output (P5)"
                        : "gradien internal di bawah ambang clip";
        if (over) g_rep.findings.push_back("P5: GRAD_CLIP hanya menormakan dl/drole; gradien internal tidak dibatasi.");
        finish(r, t);
    }

    // ---- P6: momentum tidak ikut dipulihkan ---------------------------------
    {
        double t = elapsed();
        TestResult r = mk("L4.P6", "restore does not restore momentum");
        setup_for_stress(); reinit_model(); reset_optimizer();
        Sample s = make_probe_sample(distinct_ids(6));
        for (int i = 0; i < 10; i++) train_one(s, 1e-3f);
        snapshot_save();
        std::vector<float> W0 = g_model.embed;
        for (int i = 0; i < 10; i++) train_one(s, 1e-3f);
        double m_before = l2(g_model.m_embed);
        snapshot_load();
        double m_after = l2(g_model.m_embed);
        long wdiff = 0;
        for (size_t i = 0; i < W0.size(); i++) if (W0[i] != g_model.embed[i]) wdiff++;
        bool weights_ok = (wdiff == 0);
        bool momentum_kept = std::fabs(m_before - m_after) < 1e-9;

        for (int i = 0; i < 8; i++) train_one(s, 1e-3f);
        double lossA = probe_objective(s);
        snapshot_load(); reset_optimizer();
        for (int i = 0; i < 8; i++) train_one(s, 1e-3f);
        double lossB = probe_objective(s);

        num(r, "weight_restored", weights_ok ? 1 : 0);
        num(r, "momentum_restored", momentum_kept ? 0 : 1);
        num(r, "momentum_norm_before", m_before);
        num(r, "momentum_norm_after", m_after);
        num(r, "loss_branchA_stale_m", lossA);
        num(r, "loss_branchB_fresh_m", lossB);
        num(r, "divergence", std::fabs(lossA - lossB));
        r.status = (weights_ok && momentum_kept) ? ST_WARN : ST_PASS;
        r.detail = momentum_kept
                 ? "bobot pulih, momentum TIDAK: trajektori pasca-restore menyimpang (P6)"
                 : "perilaku restore berbeda dari dugaan";
        if (momentum_kept)
            g_rep.findings.push_back("P6: snapshot_load memulihkan bobot saja; momentum basi membuat epoch pasca-restore tidak reproduktif.");
        finish(r, t);
    }

    // ---- Tangga target -------------------------------------------------------
    // A1: basis = dataset nyata; subsample agar epoch tidak terlalu lama
    {
        setup_for_stress(); reinit_model(); reset_optimizer();
        int n_total = dataset_size();
        int n_sub = stress_max_samples();
        AccDecomp base = eval_train(n_sub);
        double A0 = base.acc_window();
        struct Rung { const char* name; double target; };
        Rung rungs[6] = {
            { "very_close", A0 + 0.02 },
            { "close",      A0 + 0.10 },
            { "nominal",    0.90 },
            { "far",        0.99 },
            { "impossible", 1.01 },
            { "contra_100", 1.00 }
        };
        for (int i = 0; i < 6; i++) {
            std::string id = std::string("L4.tgt.") + rungs[i].name;
            // [T4] nominal & impossible = tier TERJAMIN, tidak boleh di-SKIP.
            bool guaranteed = (std::string(rungs[i].name) == "nominal" ||
                               std::string(rungs[i].name) == "impossible");
            if (!guaranteed && env_over(4)) { skip(id, "target rung (envelope E)"); continue; }
            double t = elapsed();
            TestResult r = mk(id, "target rung");

            if (std::string(rungs[i].name) == "contra_100") {
                std::vector<std::vector<std::string> > s;
                std::vector<std::vector<std::string> > b2 = gen_sentences(10, 4, 10, 77);
                for (size_t k = 0; k < b2.size(); k++) {
                    std::vector<std::string> a = b2[k]; a.push_back("xa"); a.push_back("ya");
                    std::vector<std::string> b = b2[k]; b.push_back("xb"); b.push_back("yb");
                    s.push_back(a); s.push_back(b);
                }
                setup_sentences(s);
            } else {
                setup_for_stress();
            }
            reinit_model(); reset_optimizer();

            TrainCfg C;
            C.target      = (float)rungs[i].target;
            C.max_epochs  = g_quick ? 20 : g_res.l4_epochs;
            C.max_samples = res_samples(g_res.l4_samples);
            C.window_metric = true;
            TrainOut O;
            if (guaranteed) { ForceScope fs; O = train_mirror(C); }
            else            { O = train_mirror(C); }
            AccDecomp a = eval_train();

            num(r, "target", rungs[i].target);
            num(r, "baseline_window", A0);
            num(r, "best_window", O.best);
            num(r, "best_all", O.best_all);
            num(r, "final_all", a.acc_all());
            num(r, "inflation", a.inflation());
            num(r, "epochs_run", O.epochs_run);
            num(r, "epochs_to_target", O.epochs_to_target);
            num(r, "restores", O.restores);
            num(r, "restarts", O.restarts);
            num(r, "unhealthy", O.unhealthy);
            num(r, "reached", O.reached ? 1 : 0);
            num(r, "last_loss", O.last_loss);
            num(r, "dataset_n", (double)dataset_size());
            num(r, "subsample_n", (double)std::min(dataset_size(), stress_max_samples()));

            bool ok = (O.fail == 0) && g_model.params_healthy();
            r.status = ok ? ST_PASS : ST_FAIL;
            r.fail = O.fail;
            char buf[256];
            std::snprintf(buf, sizeof(buf), "best_win=%.3f all=%.3f ep=%d restore=%d restart=%d n=%d %s",
                          O.best, a.acc_all(), O.epochs_run, O.restores, O.restarts,
                          dataset_size(), O.reached ? "REACHED" : "plateau");
            r.detail = buf;
            if (O.fail == 7) g_rep.findings.push_back("F7: restore-loop pada tangga target " + std::string(rungs[i].name));
            if (O.fail == 4) g_rep.findings.push_back("F4: akurasi hilang setelah restore pada " + std::string(rungs[i].name));
            finish(r, t);
        }
    }

    // ---- Headroom: LR, oversampling, patience, role-weight -------------------
    // A4: patience operating point = PATIENCE dari spok_config.h (15), bukan 50
    {
        struct Axis { const char* name; double vals[5]; int n; double operating; };
        Axis ax[4] = {
            { "lr_mult",    { 1, 3, 10, 30, 100 }, 5, 1.0 },
            { "oversample", { 1, 2, 4, 8, 16 },     5, 1.0 },
            { "patience",   { 50, 15, 5, 3, 1 },    5, (double)PATIENCE },  // [A4]
            { "role_mult",  { 1, 0, 3, 10, 30 },    5, 1.0 }
        };
        for (int a = 0; a < 4; a++) {
            std::string id = std::string("L4.hr.") + ax[a].name;
            if (env_over(4)) { skip(id, "headroom axis (envelope E)"); continue; }
            double t = elapsed();
            TestResult r = mk(id, "headroom axis");
            double last_ok = ax[a].vals[0]; int fail = 0; bool found = false;
            for (int i = 0; i < ax[a].n; i++) {
                setup_for_stress(); reinit_model(); reset_optimizer();   // [A1]
                TrainCfg C;
                C.max_epochs = g_res.hr_epochs; 
                C.max_samples = res_samples(g_res.hr_samples);
                C.target = 1.01f; C.window_metric = true;
                if (a == 0) C.lr_mult    = (float)ax[a].vals[i];
                if (a == 1) C.oversample = (float)ax[a].vals[i];
                if (a == 2) C.patience   = (int)ax[a].vals[i];
                if (a == 3) C.role_mult  = (float)ax[a].vals[i];
                TrainOut O = train_mirror(C);
                if (O.fail != 0 || !g_model.params_healthy()) { fail = O.fail; found = true; break; }
                last_ok = ax[a].vals[i];
            }
            HeadroomResult h;
            h.axis = ax[a].name;
            h.operating = ax[a].operating;                    // [A4] pakai nilai config
            h.threshold = last_ok; h.found = found; h.fail = fail;
            h.headroom = (ax[a].operating != 0) ? last_ok / ax[a].operating : last_ok;
            h.note = found ? "ambang patah ditemukan dalam rentang uji"
                           : "tidak patah di rentang uji; headroom adalah batas bawah";
            g_rep.headroom.push_back(h);
            num(r, "last_surviving", last_ok);
            num(r, "headroom", h.headroom);
            num(r, "fail_code", fail);
            r.status = ST_PASS;
            char buf[160];
            std::snprintf(buf, sizeof(buf), "ambang=%g headroom=%.2gx %s",
                          last_ok, h.headroom, found ? "(patah ditemukan)" : "(tidak patah di rentang uji)");
            r.detail = buf;
            finish(r, t);
        }
    }

    // ---- Kurva soft signal (P2/P3/P8/P10) -----------------------------------
    // A1: basis dataset nyata
    {
        {
            ForceScope fs;   // [T6] kurva soft-signal = tier TERJAMIN
            double t = elapsed();
            TestResult r = mk("L4.curve", "attention-collapse curve");
            setup_for_stress(); reinit_model(); reset_optimizer();
            TrainCfg C;
            C.max_epochs  = g_quick ? 12 : g_res.curve_epochs;  
            C.max_samples = stress_max_samples();            // [A1]
            C.target = 1.01f;
            C.window_metric = true; C.track_curve = true;
            TrainOut O = train_mirror(C);
            Sample ps = make_probe_sample(distinct_ids(std::min(6, MAXLEN)));
            ModelProbe P = probe_model(ps, true);
            double gm = 0, sm = 0, ar = 0, df = 0;
            for (size_t b = 0; b < P.blocks.size(); b++) {
                gm += P.blocks[b].gate_mean; sm += P.blocks[b].sink_mass;
                ar += P.blocks[b].attn_ratio; df += P.blocks[b].decay_floor_frac;
            }
            size_t nb = std::max((size_t)1, P.blocks.size());
            gm /= nb; sm /= nb; ar /= nb; df /= nb;
            double cs = P.blocks.empty() ? 0 : P.blocks[0].cap_sat_frac;
            double qmove = O.qmove_curve.empty() ? 0 : O.qmove_curve.back();
            num(r, "gate_mean", gm); num(r, "sink_mass", sm);
            num(r, "attn_ratio", ar); num(r, "cap_saturation", cs);
            num(r, "decay_floor_frac", df); num(r, "clip_frac", P.clip_frac);
            num(r, "ece", P.ece); num(r, "maxp_mean", P.maxp_mean);
            num(r, "conf_below_gate_frac", P.conf_below_gate);
            num(r, "qproj_last_move", qmove);
            num(r, "best_window", O.best);
            num(r, "dataset_n", (double)dataset_size());
            bool s1 = ar < S1_ATTN_RATIO, s2 = gm < S2_GATE_MEAN, s3 = sm > S3_SINK_MASS;
            bool s4 = cs > S4_CAP_SAT, s5 = P.clip_frac > S5_CLIP_FRAC, s6 = P.ece > S6_ECE;
            bool dead = (qmove < 1e-9);
            std::string sig;
            if (s1) sig += "S1 "; if (s2) sig += "S2 "; if (s3) sig += "S3 ";
            if (s4) sig += "S4 "; if (s5) sig += "S5 "; if (s6) sig += "S6 ";
            if (dead) sig += "DEAD-Q ";
            r.status = sig.empty() ? ST_PASS : ST_WARN;
            r.detail = sig.empty() ? "tidak ada soft signal" : ("soft signal: " + sig);
            if (s1 || dead) g_rep.findings.push_back("P2: cabang atensi melemah/mati (rasio RMS atau delta q_proj ~ 0).");
            if (s3) g_rep.findings.push_back("P3: sink menyerap mayoritas massa atensi.");
            if (s6) g_rep.findings.push_back("P8: kalibrasi buruk (ECE di atas ambang).");

            FILE* f = std::fopen(sp(CURVE_NAME).c_str(), "w");
            if (f) {
                std::fprintf(f, "{\n  \"window\": [");
                for (size_t i = 0; i < O.win_curve.size(); i++) std::fprintf(f, "%s%.6f", i ? "," : "", O.win_curve[i]);
                std::fprintf(f, "],\n  \"all\": [");
                for (size_t i = 0; i < O.all_curve.size(); i++) std::fprintf(f, "%s%.6f", i ? "," : "", O.all_curve[i]);
                std::fprintf(f, "],\n  \"loss\": [");
                for (size_t i = 0; i < O.loss_curve.size(); i++) std::fprintf(f, "%s%.6f", i ? "," : "", O.loss_curve[i]);
                std::fprintf(f, "],\n  \"gate_mean\": [");
                for (size_t i = 0; i < O.gate_curve.size(); i++) std::fprintf(f, "%s%.6f", i ? "," : "", O.gate_curve[i]);
                std::fprintf(f, "],\n  \"sink_mass\": [");
                for (size_t i = 0; i < O.sink_curve.size(); i++) std::fprintf(f, "%s%.6f", i ? "," : "", O.sink_curve[i]);
                std::fprintf(f, "],\n  \"attn_ratio\": [");
                for (size_t i = 0; i < O.attn_curve.size(); i++) std::fprintf(f, "%s%.6f", i ? "," : "", O.attn_curve[i]);
                std::fprintf(f, "],\n  \"qproj_move\": [");
                for (size_t i = 0; i < O.qmove_curve.size(); i++) std::fprintf(f, "%s%.8f", i ? "," : "", O.qmove_curve[i]);
                std::fprintf(f, "]\n}\n");
                std::fclose(f);
            }
            finish(r, t);
        }
    }
}

