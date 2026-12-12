// =============================================================================
//  §I L2 — NUMERIK & INPUT PATOLOGIS
// =============================================================================
static void level2() {
    setup_fallback();

    // N1/N2/N3: input degenerasi
    {
        double t = elapsed();
        TestResult r = mk("L2.N123", "degenerate inputs (PAD/UNK/L=1)");
        reinit_model(); reset_optimizer();
        int V = g_model.vocab_size;
        bool all_finite = true; double worst = 0;
        const int cases[3][2] = { {0, 6}, {1, 6}, {2, 1} };
        for (int c = 0; c < 3; c++) {
            std::vector<int> ids(cases[c][1], cases[c][0]);
            Sample s = make_probe_sample(ids);
            std::vector<float> lg((size_t)s.prefix_len * V);
            std::vector<std::vector<float> > aw;
            g_model.forward(s.ids, s.prefix_len, lg.data(), aw);
            for (size_t i = 0; i < lg.size(); i++) {
                if (!std::isfinite(lg[i])) all_finite = false;
                else worst = std::max(worst, (double)std::fabs(lg[i]));
            }
            double o = probe_objective(s);
            if (!std::isfinite(o)) all_finite = false;
        }
        num(r, "all_finite", all_finite ? 1 : 0);
        num(r, "max_abs_logit", worst);
        r.status = all_finite ? ST_PASS : ST_FAIL;
        r.fail = all_finite ? 0 : 1;
        r.detail = all_finite ? "tidak ada NaN/Inf pada input degenerasi" : "NON-FINITE lolos (F1)";
        finish(r, t);
    }

    // N4/P12: headroom panjang sekuens
    // A4: h.found = false (tidak pernah patah di 256; 256 hanya batas teruji)
    {
        double t = elapsed();
        TestResult r = mk("L2.N4", "seq_len headroom (P12)");
        reinit_model(); reset_optimizer();
        int V = g_model.vocab_size;
        const int Ls[5] = { 12, 24, 64, 128, 256 };
        int max_ok = 0; double last_ms = 0; bool fin = true;
        for (int i = 0; i < 5; i++) {
            int L = Ls[i];
            std::vector<int> ids(L);
            for (int k = 0; k < L; k++) ids[k] = 2 + (k * 7) % std::max(1, V - 2);
            std::vector<float> lg((size_t)L * V);
            std::vector<std::vector<float> > aw;
            auto ts = std::chrono::steady_clock::now();
            g_model.forward(ids.data(), L, lg.data(), aw);
            last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
            bool f = true;
            for (size_t k = 0; k < lg.size(); k++) if (!std::isfinite(lg[k])) f = false;
            if (!f) { fin = false; break; }
            max_ok = L;
        }
        num(r, "max_seq_len_ok", max_ok);
        num(r, "headroom_vs_MAXLEN", (double)max_ok / MAXLEN);
        num(r, "last_forward_ms", last_ms);
        HeadroomResult h; h.axis = "seq_len"; h.operating = MAXLEN;
        h.threshold = max_ok; h.headroom = (double)max_ok / MAXLEN;
        h.found = false;                          // [A4] tidak patah — 256 batas bawah
        h.note = "OOD: model hanya dilatih <= MAXLEN; ini batas numerik, bukan batas kualitas";
        g_rep.headroom.push_back(h);
        r.status = fin ? ST_PASS : ST_FAIL;
        r.fail = fin ? 0 : 1;
        r.detail = fin ? "OOD panjang tetap finite" : "non-finite pada panjang ekstrem";
        finish(r, t);
    }

    // N5: embedding nol
    {
        double t = elapsed();
        TestResult r = mk("L2.N5", "zero embedding rows");
        reinit_model(); reset_optimizer(); snapshot_save();
        std::vector<int> ids = distinct_ids(4);
        for (size_t i = 0; i < ids.size(); i++)
            for (int d = 0; d < g_model.dim; d++)
                g_model.embed[(size_t)ids[i] * g_model.dim + d] = 0.f;
        Sample s = make_probe_sample(ids);
        double o = probe_objective(s);
        bool fin = std::isfinite(o);
        num(r, "objective", fin ? o : -1);
        snapshot_load();
        r.status = fin ? ST_PASS : ST_FAIL;
        r.fail = fin ? 0 : 1;
        r.detail = fin ? "RMS floor menahan pembagian nol" : "objektif non-finite (F1)";
        finish(r, t);
    }

    // N6: fault injection NaN -> guard + restore
    {
        double t = elapsed();
        TestResult r = mk("L2.N6", "NaN injection -> guard + restore");
        reinit_model(); reset_optimizer(); snapshot_save();
        std::vector<float> before = g_model.blocks[3].attn.q_proj.w;
        g_model.blocks[3].attn.q_proj.w[0] = INFINITY * 0.f;   // NaN
        bool detected = !g_model.params_healthy();
        int ex = spok_export_bin(sp("should_fail.bin").c_str());
        snapshot_load();
        bool restored = g_model.params_healthy();
        long diff = 0;
        const std::vector<float>& after = g_model.blocks[3].attn.q_proj.w;
        for (size_t i = 0; i < before.size(); i++) if (before[i] != after[i]) diff++;
        num(r, "detected", detected ? 1 : 0);
        num(r, "export_rc", ex);
        num(r, "restored", restored ? 1 : 0);
        num(r, "weight_diff", (double)diff);
        bool ok = detected && (ex == -6) && restored && (diff == 0);
        r.status = ok ? ST_PASS : ST_FAIL;
        r.fail = ok ? 0 : 1;
        r.detail = ok ? "[DEF-8] menangkap & memulihkan penuh" : "guard/restore tidak sempurna";
        finish(r, t);
    }

    // N7: nilai raksasa (finite tapi absurd)
    // A3: uji apakah kanal 1e30 "sembuh" setelah training (harusnya TIDAK).
    {
        double t = elapsed();
        TestResult r = mk("L2.N7", "huge finite param (1e30)");
        reinit_model(); reset_optimizer(); snapshot_save();
        g_model.blocks[0].ffn.fc1.w[0] = 1e30f;
        bool healthy_says_ok = g_model.params_healthy();
        std::vector<int> ids = distinct_ids(4);
        Sample s = make_probe_sample(ids);
        double o = probe_objective(s);
        bool loss_guard = !std::isfinite(o);
        reset_optimizer();
        train_one(s, 1e-3f);
        bool post_finite = g_model.params_healthy();
        // [A3] periksa apakah kanal 1e30 turun setelah satu langkah Adam
        float w_after = g_model.blocks[0].ffn.fc1.w[0];
        bool kanal_recovered = std::fabs((double)w_after) < 1e20f;
        snapshot_load();
        num(r, "params_healthy_passes", healthy_says_ok ? 1 : 0);
        num(r, "objective_nonfinite", loss_guard ? 1 : 0);
        num(r, "post_train_finite", post_finite ? 1 : 0);
        num(r, "corrupt_weight_after", (double)w_after);
        num(r, "kanal_recovered", kanal_recovered ? 1 : 0);
        r.status = (healthy_says_ok && !loss_guard) ? ST_WARN : ST_PASS;
        r.detail = healthy_says_ok
                 ? "params_healthy hanya cek finite: 1e30 lolos; kanal TIDAK pernah pulih oleh Adam (WEIGHT_CLIP ±5/langkah)"
                 : "nilai raksasa tertangkap";
        if (healthy_says_ok && !loss_guard && !kanal_recovered)
         g_rep.findings.push_back("N7: params_healthy meloloskan 1e30 dan kanal TIDAK pulih setelah satu langkah Adam. Butuh cek magnitudo eksplisit.");
        finish(r, t);
    }

    // N8: clean_word pada non-ASCII
    {
        double t = elapsed();
        TestResult r = mk("L2.N8", "clean_word non-ASCII");
        const char* probe[5] = { "cafe", "caf\xc3\xa9", "na\xc3\xafve",
                                 "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", "\xf0\x9f\x98\x80" };
        int emptied = 0; std::string detail;
        for (int i = 0; i < 5; i++) {
            std::string w = clean_word(probe[i]);
            if (w.empty()) emptied++;
            detail += std::string(probe[i]) + "->" + (w.empty() ? "(kosong)" : w) + " ";
        }
        num(r, "emptied_of_5", emptied);
        r.status = (emptied > 0) ? ST_WARN : ST_PASS;
        r.detail = "kata non-ASCII murni dibuang isalnum: " + detail;
        g_rep.findings.push_back("clean_word() membuang kata non-ASCII murni (isalnum C-locale). Data UTF-8 hilang diam-diam.");
        finish(r, t);
    }

    // N9: OOV
    {
        double t = elapsed();
        TestResult r = mk("L2.N9", "100% OOV inference");
        reinit_model(); reset_optimizer();
        std::vector<int> ids;
        for (int i = 0; i < 10; i++) ids.push_back(g_tokenizer.encode("zzunknownzz"));
        int nxt = 0;
        float conf = spok_predict(ids.data(), (int)ids.size(), &nxt);
        num(r, "confidence", conf);
        num(r, "next_id", nxt);
        bool fin = std::isfinite(conf);
        r.status = fin ? ST_PASS : ST_FAIL;
        r.fail = fin ? 0 : 1;
        r.detail = fin ? "degradasi graceful (semua UNK)" : "confidence non-finite";
        finish(r, t);
    }

    // N10: guard argumen API (H2)
    {
        double t = elapsed();
        TestResult r = mk("L2.N10", "API argument guards");
        int nxt = -1;
        float c1 = spok_predict(NULL, 4, &nxt);
        float c2 = spok_predict(NULL, 0, NULL);
        std::vector<int> ids = distinct_ids(3);
        float c3 = spok_predict(ids.data(), 3, NULL);
        int g1 = spok_generate(NULL, 0, NULL, 0);
        char buf[8]; int g2 = spok_generate_text("", buf, 8);
        spok_get_layer_activations(-1, NULL);
        spok_get_layer_activations(9999, NULL);
        bool ok = (c1 == 0.f && c2 == 0.f && std::isfinite(c3) && g1 == 0 && g2 == 0);
        num(r, "null_predict", c1); num(r, "null_out_predict", c3);
        r.status = ok ? ST_PASS : ST_FAIL;
        r.fail = ok ? 0 : 2;
        r.detail = ok ? "semua guard argumen menahan" : "guard argumen bocor";
        finish(r, t);
    }

    // N11: fuzz biner (F2/F5)
    {
        double t = elapsed();
        TestResult r = mk("L2.N11", "binary fuzz reject");
        reinit_model(); reset_optimizer();
        std::string good = sp("fuzz_base.bin");
        spok_export_bin(good.c_str());
        std::vector<uint8_t> base;
        {
            FILE* f = std::fopen(good.c_str(), "rb");
            if (f) {
                std::fseek(f, 0, SEEK_END); long sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
                if (sz > 0) {
                    base.resize((size_t)sz);
                    if (std::fread(base.data(), 1, (size_t)sz, f) != (size_t)sz) base.clear();
                }
                std::fclose(f);
            }
        }
        int rejected = 0, tried = 0, nan_accept = 0;
        if (base.size() > 64) {
            const size_t cuts[6] = { 0, 4, 16, 28, base.size() / 2, base.size() - 4 };
            for (int i = 0; i < 6; i++) {
                size_t c = std::min(cuts[i], base.size());
                std::vector<uint8_t> b(base.begin(), base.begin() + c);
                tried++;
                int rc = spok_load_weights_from_memory(b.data(), (int)b.size());
                if (rc != 0) rejected++;
            }
            { std::vector<uint8_t> b = base; b[24] ^= 0xFF; tried++;
              if (spok_load_weights_from_memory(b.data(), (int)b.size()) != 0) rejected++; }
            { std::vector<uint8_t> b = base; b[20] ^= 0xFF; tried++;
              if (spok_load_weights_from_memory(b.data(), (int)b.size()) != 0) rejected++; }
            { std::vector<uint8_t> b = base;
              uint32_t nanbits = 0x7FC00000u;
              std::memcpy(&b[40], &nanbits, 4); tried++;
              int rc = spok_load_weights_from_memory(b.data(), (int)b.size());
              if (rc != 0) rejected++; else nan_accept++; }
        }
        reinit_model(); reset_optimizer();
        num(r, "tried", tried); num(r, "rejected", rejected);
        num(r, "nan_accepted", nan_accept);
        r.status = (tried > 0 && rejected == tried) ? ST_PASS : ST_WARN;
        r.detail = (tried > 0 && rejected == tried) ? "semua bin rusak ditolak, tanpa crash"
                                                    : "ada bin rusak diterima / ekspor gagal";
        finish(r, t);
    }

    // N12: pertumbuhan memori (F6)
    {
        double t = elapsed();
        TestResult r = mk("L2.N12", "memory growth (F6)");
        setup_fallback(); reinit_model(); reset_optimizer();
        double rss0 = peak_rss_mb();
        TrainCfg C; C.max_epochs = g_quick ? 3 : 8; C.max_samples = 32;
        C.target = 1.01f; C.window_metric = true;
        TrainOut O = train_mirror(C);
        double rss1 = peak_rss_mb();
        double ratio = (rss0 > 1e-6) ? rss1 / rss0 : 1.0;
        num(r, "rss_before_mb", rss0);
        num(r, "rss_after_mb", rss1);
        num(r, "growth_ratio", ratio);
        num(r, "epochs", O.epochs_run);
        if (rss0 <= 1e-6) {
            r.status = ST_SKIP;
            r.detail = "getrusage tidak tersedia di platform ini";
        } else {
            bool f6 = ratio > 2.0;
            r.status = f6 ? ST_FAIL : ST_PASS;
            r.fail = f6 ? 6 : 0;
            r.detail = f6 ? "peak RSS naik >2x (indikasi leak)" : "pertumbuhan memori terkendali";
        }
        finish(r, t);
    }
}

