// =============================================================================
//  §J L3 — DATASET SINTETIS & KAPASITAS
// =============================================================================
static std::vector<std::vector<std::string> > gen_sentences(int n, int words,
                                                            int pool, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<std::string> vocab;
    for (int i = 0; i < pool; i++) {
        char b[32]; std::snprintf(b, sizeof(b), "w%04d", i);
        vocab.push_back(b);
    }
    std::vector<std::vector<std::string> > out;
    for (int i = 0; i < n; i++) {
        std::vector<std::string> s;
        for (int k = 0; k < words; k++) s.push_back(vocab[rng() % vocab.size()]);
        out.push_back(s);
    }
    return out;
}

static void write_sentences(const std::string& path,
                            const std::vector<std::vector<std::string> >& s) {
    std::ofstream f(path.c_str());
    if (!f.is_open()) return;
    for (size_t i = 0; i < s.size(); i++) {
        for (size_t k = 0; k < s[i].size(); k++) { if (k) f << ' '; f << s[i][k]; }
        f << '\n';
    }
}

static void level3() {
    g_eval_cap = 128;
    ensure_dir(sp("cases"));

    struct Case { const char* name; int n; int words; int pool; bool contra; bool split; };
    const Case cases[] = {
        { "one",    1,   6,   6,  false, false },
        { "small",  20,  6,  40,  false, false },
        { "dup",    40,  6,   6,  false, false },
        { "contra", 40,  6,  12,  true,  false },
        { "long",   12, 128, 60,  false, false },
        { "big",   500,  6, 400,  false, true  }
    };

    for (int c = 0; c < 6; c++) {
        std::string id = std::string("L3.") + cases[c].name;
        if (env_over(4)) { skip(id, "dataset stress (envelope E)"); continue; }
        double t = elapsed();
        TestResult r = mk(id, "dataset stress");

        std::vector<std::vector<std::string> > s;
        if (cases[c].contra) {
            std::vector<std::vector<std::string> > b2 = gen_sentences(20, 4, 12, 99);
            for (size_t i = 0; i < b2.size(); i++) {
                std::vector<std::string> a = b2[i]; a.push_back("taila"); a.push_back("enda");
                std::vector<std::string> b = b2[i]; b.push_back("tailb"); b.push_back("endb");
                s.push_back(a); s.push_back(b);
            }
        } else if (std::string(cases[c].name) == "dup") {
            std::vector<std::string> one;
            for (int k = 0; k < 6; k++) { char b[16]; std::snprintf(b, sizeof(b), "d%d", k); one.push_back(b); }
            for (int i = 0; i < 40; i++) s.push_back(one);
        } else {
            s = gen_sentences(cases[c].n, cases[c].words, cases[c].pool, 100 + c);
        }

        std::string dir = sp(std::string("cases/") + cases[c].name);
        ensure_dir(dir);
        write_sentences(dir + "/data.txt", s);
        std::vector<std::vector<std::string> > back = read_dir_sentences(dir);
        num(r, "file_sentences", (double)back.size());

        if (cases[c].split) setup_split(s, 0.8);
        else                setup_sentences(s);
        reinit_model(); reset_optimizer();

        num(r, "input_sentences", (double)s.size());
        // [A4] label yang benar: untuk kasus split, g_sentences = train split
        // (bukan hasil dedup). "dedup_sentences" menyesatkan pada kasus big.
        num(r, "train_sentences", (double)g_sentences.size());
        num(r, "samples", (double)dataset_size());
        num(r, "vocab", (double)g_tokenizer.id2word.size());
        num(r, "holdout_samples", (double)g_evalset.size());
        long wins = 0; for (size_t i = 0; i < g_winflag.size(); i++) if (g_winflag[i]) wins++;
        num(r, "window_samples", (double)wins);

        TrainCfg C;
        C.max_epochs  = g_quick ? 2 : g_res.l3_epochs;
        C.max_samples = L3_MAX_SAMPLES;
        C.target      = 1.01f;
        C.window_metric = true;
        TrainOut O = train_mirror(C);

        AccDecomp a = eval_train();
        num(r, "acc_all", a.acc_all());
        num(r, "acc_window", a.acc_window());
        num(r, "acc_sink", a.acc_sink());
        num(r, "acc_p0", a.acc_p0());
        num(r, "acc_p1", a.acc_p1());
        num(r, "inflation", a.inflation());
        num(r, "epochs", O.epochs_run);
        num(r, "restores", O.restores);
        num(r, "healthy", g_model.params_healthy() ? 1 : 0);
        if (!g_evalset.empty()) {
            AccDecomp ho = eval_holdout();
            num(r, "acc_holdout_window", ho.acc_window());
            num(r, "generalization_gap", a.acc_window() - ho.acc_window());
        }

        bool ok = g_model.params_healthy() && O.fail == 0;
        r.status = ok ? ST_PASS : ST_FAIL;
        r.fail = O.fail;
        // [A4] acc_p0/p1 ikut dicetak agar inflasi bisa ditafsirkan di konsol
        char buf[256];
        std::snprintf(buf, sizeof(buf), "all=%.3f win=%.3f infl=%+.3f p0=%.3f p1=%.3f n=%d%s",
                      a.acc_all(), a.acc_window(), a.inflation(),
                      a.acc_p0(), a.acc_p1(), dataset_size(),
                      cases[c].split ? " [split]" : "");
        r.detail = buf;

        if (a.inflation() > 0.10)
            g_rep.findings.push_back(std::string("P4: inflasi metrik (acc_all-acc_window) pada kasus ") +
                                     cases[c].name + " -> " + buf);
        if (!g_evalset.empty()) {
            AccDecomp ho = eval_holdout();
            if (a.acc_window() - ho.acc_window() > 0.25)
                g_rep.findings.push_back("Overfit terukur: gap train-holdout > 0.25 pada kasus " +
                                         std::string(cases[c].name));
        }
        finish(r, t);
    }

    // label-noise headroom
    // A4: headroom dihitung sebagai ambang absolut (0.50), bukan rasio terhadap 0
    {
        double t = elapsed();
        TestResult r = mk("L3.noise", "label-noise headroom");
        setup_fallback(); reinit_model(); reset_optimizer();
        std::vector<Sample> pristine = g_dataset;
        const double rates[4] = { 0.0, 0.10, 0.30, 0.50 };
        double last_ok = 0; bool any_fail = false; int failcode = 0;
        std::mt19937 rng(555);
        for (int i = 0; i < 4; i++) {
            g_dataset = pristine;
            for (size_t k = 0; k < g_dataset.size(); k++)
                for (int t2 = 0; t2 < g_dataset[k].prefix_len; t2++)
                    if ((double)(rng() % 1000) / 1000.0 < rates[i])
                        g_dataset[k].targets[t2] = 2 + rng() % std::max(1, g_model.vocab_size - 2);
            reinit_model(); reset_optimizer();
            TrainCfg C; C.max_epochs = g_res.hr_epochs; C.max_samples = 48;
            C.target = 1.01f; C.window_metric = true;
            TrainOut O = train_mirror(C);
            if (O.fail || !g_model.params_healthy()) { any_fail = true; failcode = O.fail; break; }
            last_ok = rates[i];
        }
        g_dataset = pristine;
        rebuild_flags();
        HeadroomResult h; h.axis = "label_noise";
        h.operating = 0.0;                          // kondisi operasi = 0% noise
        h.threshold = last_ok;                      // ambang kegagalan (atau batas teruji)
        h.headroom = last_ok;                       // [A4] ambang absolut, bukan rasio
        h.found = any_fail; h.fail = failcode;
        h.note = any_fail
               ? "ambang noise ditemukan; di atasnya train_mirror gagal"
               : "bertahan sampai 50% noise (kapasitas hafal); ambang sebenarnya mungkin lebih tinggi";
        g_rep.headroom.push_back(h);
        num(r, "max_noise_survived", last_ok);
        r.status = ST_PASS;
        r.detail = any_fail ? "ditemukan ambang kegagalan noise"
                            : "bertahan sampai 50% noise (kapasitas hafal)";
        finish(r, t);
    }
    g_eval_cap = EVAL_CAP;

    // [T3/bridge] Modul P/B/X/S = tier WAJIB, dipaksa selesai (ForceScope di
    // dalam masing-masing). Dipanggil di sini sampai spok_stress.cpp punya
    // dispatch sendiri untuk --levels=7.
    level_extra();
}

