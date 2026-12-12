//  §G L0 — PARITAS & INVARIAN
// =============================================================================
static bool level0() {
    bool gate_ok = true;

    // L0.1 selftest paket modern
    {
        double t = elapsed();
        TestResult r = mk("L0.1", "modern::selftest");
        bool ok = modern::selftest(false);
        r.status = ok ? ST_PASS : ST_FAIL;
        r.detail = ok ? "gradien paket modern konsisten" : "gradien paket modern MELESET";
        if (!ok) { r.fail = 3; gate_ok = false; }
        finish(r, t);
    }

    // L0.2 kit.init tidak mengambil RNG
    {
        double t = elapsed();
        TestResult r = mk("L0.2", "kit.init zero RNG draw");
        std::mt19937 a(SEED), b(SEED);
        modern::AttentionKit k; k.init(DIM, GQA_HEADS, a);
        bool nodraw = (a == b);
        r.status = nodraw ? ST_PASS : ST_FAIL;
        r.detail = nodraw ? "urutan RNG init lama utuh" : "kit mengambil angka RNG -> init lama bergeser";
        if (!nodraw) gate_ok = false;
        finish(r, t);
    }

    // L0.3 konsistensi sink host vs MODERN_SINK_TOKENS
    {
        double t = elapsed();
        TestResult r = mk("L0.3", "sink_size host == MODERN_SINK_TOKENS");
        num(r, "MODERN_SINK_TOKENS", MODERN_SINK_TOKENS);
        num(r, "host_sink_size", 2);
        bool ok = (MODERN_SINK_TOKENS == 2);
        r.status = ok ? ST_PASS : ST_FAIL;
        r.detail = ok ? "pengecualian posisi konsisten" : "MISMATCH: decay/sink exempt tidak sinkron dgn dataset";
        if (!ok) gate_ok = false;
        finish(r, t);
    }

    // L0.4 mirror dataset == dataset host
    {
        double t = elapsed();
        TestResult r = mk("L0.4", "mirror dataset identik host");
        setup_folder_like_host();
        std::vector<Sample> ms; std::vector<char> mf;
        mirror_build(g_sentences, ms, mf);
        bool ok = (ms.size() == g_dataset.size());
        long diff = 0;
        if (ok) {
            for (size_t i = 0; i < ms.size(); i++)
                for (int k = 0; k < MAXLEN; k++) {
                    if (ms[i].ids[k] != g_dataset[i].ids[k]) diff++;
                    if (ms[i].targets[k] != g_dataset[i].targets[k]) diff++;
                    if (ms[i].labels[k] != g_dataset[i].labels[k]) diff++;
                }
            ok = (diff == 0);
        }
        num(r, "host_samples", (double)g_dataset.size());
        num(r, "mirror_samples", (double)ms.size());
        num(r, "field_diff", (double)diff);
        r.status = ok ? ST_PASS : ST_FAIL;
        r.detail = ok ? "flag jendela dapat dipercaya" : "mirror tidak identik -> metrik terdekomposisi tidak valid";
        if (!ok) gate_ok = false;
        finish(r, t);
    }

    // L0.5 determinisme forward
    {
        double t = elapsed();
        TestResult r = mk("L0.5", "determinisme forward (seed 42)");
        reinit_model(); reset_optimizer();
        Sample s = make_probe_sample(distinct_ids(std::min(6, MAXLEN)));
        int L = s.prefix_len, V = g_model.vocab_size;
        std::vector<float> a((size_t)L * V), b((size_t)L * V);
        std::vector<std::vector<float> > aw;
        g_model.forward(s.ids, L, a.data(), aw);
        reinit_model(); reset_optimizer();
        g_model.forward(s.ids, L, b.data(), aw);
        long nd = 0; double md = 0;
        for (size_t i = 0; i < a.size(); i++) {
            if (a[i] != b[i]) nd++;
            md = std::max(md, (double)std::fabs(a[i] - b[i]));
        }
        num(r, "bit_diff", (double)nd); num(r, "max_abs_diff", md);
        r.status = (nd == 0) ? ST_PASS : ST_FAIL;
        r.detail = (nd == 0) ? "bit-identik" : "TIDAK deterministik";
        if (nd) gate_ok = false;
        finish(r, t);
    }

    // L0.6 paritas jalur legacy pada level skor (vs referensi v5.0 independen)
    {
        double t = elapsed();
        TestResult r = mk("L0.6", "legacy-mode attention parity");
        reinit_model(); reset_optimizer();
        TransformerBlock& B = g_model.blocks[0];
        int L = std::min(8, MAXLEN), D = g_model.dim;
        std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 0.5f);
        std::vector<float> x((size_t)L * D);
        for (size_t i = 0; i < x.size(); i++) x[i] = nd(rng);

        apply_kit_flags(false, false, false, false, false);
        const float* xp = B.attn.kit.prepare(x.data(), L);
        std::vector<float> q, k, v;
        B.attn._proj(xp, L, q, k, v);
        B.attn.apply_rope(q, k, L, B.attn.head_dim, B.attn.num_heads, D);
        B.attn._qk_norm_fwd(q, k, L);
        float invsd = 1.f / std::sqrt((float)B.attn.head_dim);
        std::vector<float> got((size_t)B.attn.num_heads * L * L, 0.f);
        B.attn.kit.scores(q.data(), k.data(), L, invsd, got.data());

        // referensi v5.0 (rumus host lama, ditulis independen)
        std::vector<float> ref((size_t)B.attn.num_heads * L * L, 0.f);
        for (int h = 0; h < B.attn.num_heads; h++) {
            float slope = 1.0f / std::pow(2.0f, h + 1);
            for (int i = 0; i < L; i++) {
                float mx = -1e9f;
                for (int j = 0; j <= i; j++) {
                    float sc = 0;
                    for (int d = 0; d < B.attn.head_dim; d++)
                        sc += q[(size_t)i * D + h * B.attn.head_dim + d] *
                              k[(size_t)j * D + h * B.attn.head_dim + d];
                    sc *= invsd;
                    float dist = (j < 2) ? 0.f : (float)(j - i);
                    sc += slope * dist;
                    sc = clampf(sc, -60.f, 60.f);
                    ref[(size_t)h * L * L + (size_t)i * L + j] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0;
                for (int j = 0; j <= i; j++) {
                    float e = std::exp(ref[(size_t)h * L * L + (size_t)i * L + j] - mx);
                    ref[(size_t)h * L * L + (size_t)i * L + j] = e; sum += e;
                }
                if (sum < 1e-30f) sum = 1e-30f;
                for (int j = 0; j <= i; j++) ref[(size_t)h * L * L + (size_t)i * L + j] /= sum;
            }
        }
        double md = 0;
        for (size_t i = 0; i < ref.size(); i++) md = std::max(md, (double)std::fabs(ref[i] - got[i]));
        num(r, "max_abs_diff", md);
        bool ok = md < 1e-5;
        r.status = ok ? ST_PASS : ST_FAIL;
        r.detail = ok ? "MODERN off == v5.0 (skor)" : "jalur legacy TIDAK mereproduksi v5.0";
        if (!ok) gate_ok = false;
        restore_kit_flags_from_config();
        finish(r, t);
    }

    // L0.7 LogitGuard = fungsi cap yang didokumentasikan
    {
        double t = elapsed();
        TestResult r = mk("L0.7", "LogitGuard cap exactness");
        std::vector<float> raw(9), z(9);
        for (int i = 0; i < 9; i++) raw[i] = -40.f + 10.f * i;
        for (int i = 0; i < 9; i++) z[i] = raw[i];
        modern::LogitGuard::forward(z.data(), 9);
        double md = 0; bool bounded = true;
        for (int i = 0; i < 9; i++) {
            double expect = modern::LogitGuard::enabled()
                          ? MODERN_FINAL_LOGIT_CAP * std::tanh(raw[i] / MODERN_FINAL_LOGIT_CAP)
                          : raw[i];
            md = std::max(md, std::fabs(expect - (double)z[i]));
            if (modern::LogitGuard::enabled() &&
                std::fabs((double)z[i]) > MODERN_FINAL_LOGIT_CAP + 1e-4) bounded = false;
        }
        num(r, "max_abs_diff", md); num(r, "bounded", bounded ? 1 : 0);
        r.status = (md < 1e-4 && bounded) ? ST_PASS : ST_FAIL;
        r.detail = (md < 1e-4 && bounded) ? "cap sesuai rumus & terbatas" : "cap menyimpang";
        if (r.status == ST_FAIL) gate_ok = false;
        finish(r, t);
    }

    // L0.8 BIN roundtrip (F5) — path sandbox
    {
        double t = elapsed();
        TestResult r = mk("L0.8", "BIN roundtrip (F5)");
        reinit_model(); reset_optimizer();
        Sample s = make_probe_sample(distinct_ids(std::min(6, MAXLEN)));
        int L = s.prefix_len, V = g_model.vocab_size;
        std::vector<float> a((size_t)L * V), b((size_t)L * V);
        std::vector<std::vector<float> > aw;
        g_model.forward(s.ids, L, a.data(), aw);
        std::string path = sp("roundtrip.bin");
        int ex = spok_export_bin(path.c_str());
        int im = (ex == 0) ? spok_import_bin(path.c_str()) : -99;
        long nd = 0; double md = 0;
        if (im == 0) {
            g_model.forward(s.ids, L, b.data(), aw);
            for (size_t i = 0; i < a.size(); i++) {
                if (a[i] != b[i]) nd++;
                md = std::max(md, (double)std::fabs(a[i] - b[i]));
            }
        }
        num(r, "export_rc", ex); num(r, "import_rc", im);
        num(r, "bit_diff", (double)nd); num(r, "max_abs_diff", md);
        bool ok = (ex == 0 && im == 0 && nd == 0);
        r.status = ok ? ST_PASS : ST_FAIL;
        r.fail = ok ? 0 : 5;
        r.detail = ok ? "bobot pulang-pergi utuh" : "roundtrip GAGAL";
        if (!ok) gate_ok = false;
        finish(r, t);
    }

    // L0.9 snapshot guard ukuran (H1)
    {
        double t = elapsed();
        TestResult r = mk("L0.9", "snapshot size guard (H1)");
        reinit_model(); reset_optimizer();
        snapshot_save();
        size_t expect = snapshot_expected_size();
        bool ok = (expect == g_snapshot.size());
        num(r, "expected", (double)expect);
        num(r, "actual", (double)g_snapshot.size());
        r.status = ok ? ST_PASS : ST_FAIL;
        r.detail = ok ? "layout snapshot cocok" : "layout snapshot TIDAK cocok";
        if (!ok) gate_ok = false;
        finish(r, t);
    }

    if (!gate_ok) {
        g_rep.aborted = true;
        g_rep.abort_reason = "L0 gagal: kontrak paritas/invarian rusak. L1..L5 dibatalkan.";
    }
    return gate_ok;
}

// =============================================================================
