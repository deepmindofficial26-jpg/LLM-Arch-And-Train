// =============================================================================
//  §X — PERBURUAN BUG ARSITEKTUR DASAR  [Poin 4]
//  Tier WAJIB. Lima hipotesis yang belum pernah diuji.
// =============================================================================
static void level_arch() {
    ForceScope fs;

    // ---- X.1 tabrakan label role pada posisi terakhir -------------------
    {
        double t = elapsed();
        TestResult r = mk("X.1", "role label collision");
        setup_fallback();
        std::vector<int> wid = distinct_ids(MAXLEN + 4);
        std::vector<Sample> ds; std::vector<char> fl;
        mirror_push(wid, ds, fl);
        int dup = 0, first_a = -1, first_b = -1;
        if (!ds.empty() && ds[0].prefix_len == MAXLEN) {
            std::unordered_set<int> seen;
            for (int i = 0; i < MAXLEN; i++) {
                int lb = ds[0].labels[i];
                if (!seen.insert(lb).second) {
                    dup++;
                    if (first_a < 0) { first_a = i; }
                }
            }
            for (int i = 0; i < MAXLEN && first_a >= 0; i++)
                if (i != first_a && ds[0].labels[i] == ds[0].labels[first_a]) { first_b = i; break; }
        }
        num(r, "collisions", dup);
        num(r, "pos_a", first_a); num(r, "pos_b", first_b);
        num(r, "NCLASSES", NCLASSES); num(r, "MAXLEN", MAXLEN);
        r.status = (dup > 0) ? ST_WARN : ST_PASS;
        char buf[192];
        if (dup > 0)
            std::snprintf(buf, sizeof(buf),
                          "posisi %d dan %d memakai label sama (%d) -> role head buta di ekor jendela",
                          first_b, first_a, NCLASSES - 1);
        else
            std::snprintf(buf, sizeof(buf), "semua label posisi unik");
        r.detail = buf;
        if (dup > 0)
            g_rep.findings.push_back("X.1: labels[i]=min(i+2,NCLASSES-1) membuat 2 posisi terakhir berlabel sama. Role loss tidak bisa memisahkan ekor jendela.");
        finish(r, t);
    }

    // ---- X.2 kebocoran jendela tumpang tindih ---------------------------
    {
        double t = elapsed();
        TestResult r = mk("X.2", "window overlap leakage");
        setup_fallback();
        std::vector<int> wid = distinct_ids(MAXLEN + 6);
        std::vector<Sample> ds; std::vector<char> fl;
        mirror_push(wid, ds, fl);
        double pos_same = 0.0, content_ov = 0.0;
        if (ds.size() >= 2) {
            int same = 0;
            for (int i = 0; i < MAXLEN; i++) if (ds[0].ids[i] == ds[1].ids[i]) same++;
            pos_same = (double)same / MAXLEN;
            std::unordered_set<int> a, b;
            for (int i = MODERN_SINK_TOKENS; i < MAXLEN; i++) {
                a.insert(ds[0].ids[i]); b.insert(ds[1].ids[i]);
            }
            int inter = 0;
            for (std::unordered_set<int>::iterator it = a.begin(); it != a.end(); ++it)
                if (b.count(*it)) inter++;
            int uni = (int)a.size();
            content_ov = (uni > 0) ? (double)inter / uni : 0.0;
        }
        num(r, "windows", (double)ds.size());
        num(r, "positional_same_frac", pos_same);
        num(r, "content_overlap_frac", content_ov);
        bool leak = (content_ov > 0.70);
        r.status = leak ? ST_WARN : ST_PASS;
        char buf[192];
        std::snprintf(buf, sizeof(buf), "overlap isi antar-jendela berurutan = %.1f%%", 100.0 * content_ov);
        r.detail = buf;
        if (leak)
            g_rep.findings.push_back("X.2: jendela berurutan berbagi >70% isi. Evaluasi per-jendela BUKAN generalisasi; harus split per-kalimat.");
        finish(r, t);
    }

    // ---- X.3 safe_id memetakan OOV ke kata terakhir ---------------------
    {
        double t = elapsed();
        TestResult r = mk("X.3", "safe_id OOV aliasing");
        setup_fallback(); reinit_model(); reset_optimizer();
        int V = g_model.vocab_size;
        int mapped = g_model.safe_id(V + 100);
        bool to_last = (mapped == V - 1);
        bool to_unk  = (mapped == 1);
        std::vector<int> hi(4, V + 100), last(4, V - 1), unk(4, 1);
        std::vector<float> lh((size_t)4 * V), ll((size_t)4 * V), lu((size_t)4 * V);
        std::vector<std::vector<float> > aw;
        g_model.forward(hi.data(),   4, lh.data(), aw);
        g_model.forward(last.data(), 4, ll.data(), aw);
        g_model.forward(unk.data(),  4, lu.data(), aw);
        double d_last = 0, d_unk = 0;
        for (size_t i = 0; i < lh.size(); i++) {
            d_last = std::max(d_last, (double)std::fabs(lh[i] - ll[i]));
            d_unk  = std::max(d_unk,  (double)std::fabs(lh[i] - lu[i]));
        }
        num(r, "vocab", V); num(r, "mapped_id", mapped);
        num(r, "delta_vs_last", d_last); num(r, "delta_vs_unk", d_unk);
        r.status = to_last ? ST_WARN : ST_PASS;
        char buf[192];
        if (to_last)
            std::snprintf(buf, sizeof(buf),
                          "id %d dipetakan ke %d (kata TERAKHIR), bukan UNK; delta_vs_last=%.3g",
                          V + 100, mapped, d_last);
        else
            std::snprintf(buf, sizeof(buf),
                          "OOV dipetakan aman (mapped=%d, unk=%d)",
                          mapped, to_unk ? 1 : 0);
        r.detail = buf;
        if (to_last)
            g_rep.findings.push_back("X.3: safe_id() meng-clamp id di atas vocab ke kata terakhir. OOV liar Diam-diam menjadi kata nyata, bukan <unk>.");
        finish(r, t);
    }

    // ---- X.4 weight decay menekan gamma & LayerScale -------------------
    {
        double t = elapsed();
        TestResult r = mk("X.4", "weight decay squeeze on gamma/LayerScale");
        setup_fallback(); reinit_model(); reset_optimizer();
        double as0 = 0, g0 = 0;
        int D = g_model.dim;
        for (int d = 0; d < D; d++) { as0 += g_model.blocks[0].attn_scale[d]; g0 += g_model.blocks[0].ln1.gamma[d]; }
        as0 /= D; g0 /= D;

        int old_every = g_eval_every; g_eval_every = 5;
        TrainCfg C;
        C.max_epochs = g_quick ? 40 : 120;
        C.max_samples = 24; C.target = 1.01f; C.window_metric = true;
        TrainOut O = train_mirror(C);
        g_eval_every = old_every;

        double as1 = 0, g1 = 0, as_min = 1e9;
        for (int d = 0; d < D; d++) {
            as1 += g_model.blocks[0].attn_scale[d];
            g1  += g_model.blocks[0].ln1.gamma[d];
            as_min = std::min(as_min, (double)g_model.blocks[0].attn_scale[d]);
        }
        as1 /= D; g1 /= D;
        num(r, "epochs", O.epochs_run);
        num(r, "attn_scale_before", as0); num(r, "attn_scale_after", as1);
        num(r, "attn_scale_min", as_min);
        num(r, "gamma_before", g0); num(r, "gamma_after", g1);
        num(r, "attn_scale_ratio", (as0 > 1e-12) ? as1 / as0 : 0.0);
        num(r, "WEIGHT_DECAY", WEIGHT_DECAY);
        bool squeeze = (as0 > 1e-12 && as1 < 0.5 * as0);
        r.status = squeeze ? ST_WARN : ST_PASS;
        char buf[192];
        std::snprintf(buf, sizeof(buf), "attn_scale %.4f -> %.4f (min %.4f), gamma %.3f -> %.3f",
                      as0, as1, as_min, g0, g1);
        r.detail = buf;
        if (squeeze)
            g_rep.findings.push_back("X.4: WEIGHT_DECAY menekan LayerScale >50%. Kontribusi atensi menyusut ke floor 0.01 pada latihan panjang.");
        finish(r, t);
    }

    // ---- X.5 dominasi pos_embed (ablasi) --------------------------------
    {
        double t = elapsed();
        TestResult r = mk("X.5", "pos_embed dominance (ablation)");
        setup_fallback(); reinit_model(); reset_optimizer(); snapshot_save();
        int L = std::min(MAXLEN, 12), V = g_model.vocab_size;
        Sample s = make_probe_sample(distinct_ids(L));
        std::vector<float> la((size_t)L * V), lb((size_t)L * V);
        std::vector<std::vector<float> > aw;
        g_model.forward(s.ids, L, la.data(), aw);
        std::fill(g_model.pos_embed.begin(), g_model.pos_embed.end(), 0.f);
        g_model.forward(s.ids, L, lb.data(), aw);
        snapshot_load();

        const float* ra = &la[(size_t)(L - 1) * V];
        const float* rb = &lb[(size_t)(L - 1) * V];
        double ma = ra[0], mb = rb[0], sa = 0, sb = 0, md = 0;
        for (int v = 1; v < V; v++) { ma = std::max(ma, (double)ra[v]); mb = std::max(mb, (double)rb[v]); }
        for (int v = 0; v < V; v++) { sa += std::exp(ra[v] - ma); sb += std::exp(rb[v] - mb); }
        double kl = 0;
        for (int v = 0; v < V; v++) {
            double pa = std::exp(ra[v] - ma) / sa, pb = std::exp(rb[v] - mb) / sb;
            if (pa > 1e-12 && pb > 1e-12) kl += pa * std::log(pa / pb);
            md = std::max(md, std::fabs((double)ra[v] - (double)rb[v]));
        }
        num(r, "pos_embed_floats", (double)g_model.pos_embed.size());
        num(r, "max_logit_delta", md);
        num(r, "kl_with_vs_without", kl);
        bool dom = (kl > 1.0);
        r.status = dom ? ST_WARN : ST_PASS;
        char buf[192];
        std::snprintf(buf, sizeof(buf), "KL(pos_embed on/off)=%.4f, max|delta logit|=%.4f", kl, md);
        r.detail = buf;
        if (dom)
            g_rep.findings.push_back("X.5: pos_embed mendominasi distribusi (KL>1). Posisi absolut menimpa sinyal konten; berisiko saat jendela digeser.");
        finish(r, t);
    }
}

