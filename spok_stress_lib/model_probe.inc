// =============================================================================
//  §E PROBE MODEL (soft signal)
//  [L1] Input probe WAJIB identik dengan TransformerModel::forward, termasuk
//       penjumlahan position embedding (R2). Kalau tidak, semua metrik di bawah
//       (attn_ratio, gate_mean, sink_mass, ece) mengukur model yang BERBEDA.
//  [L3] Di akhir, logit dihitung ulang dari hidden state probe dan dibandingkan
//       dengan g_model.forward() sebagai parity gate.
// =============================================================================
static ModelProbe probe_model(const Sample& s, bool deep_cap) {
    ModelProbe P;
    int L = s.prefix_len, V = g_model.vocab_size, D = g_model.dim;
    if (L <= 0 || V <= 0 || D <= 0) return P;
    int ts = L * D;
    std::vector<float> x(ts);
    for (int t = 0; t < L; t++) {
        int id = g_model.safe_id(s.ids[t]);
        std::copy(&g_model.embed[(size_t)id * D], &g_model.embed[(size_t)id * D] + D, &x[t * D]);
        // [L1] position embedding — PERSIS seperti engine (clamp bila OOD)
        int pos = std::min(t, MAXLEN - 1);
        const float* pe = &g_model.pos_embed[(size_t)pos * D];
        for (int d2 = 0; d2 < D; d2++) x[t * D + d2] += pe[d2];
    }
    P.blocks.resize(g_model.num_blocks);
    std::vector<float> n1(ts), ao(ts), res(ts), n2(ts), fo(ts), out(ts), fh(FFN_DIM);

    for (int b = 0; b < g_model.num_blocks; b++) {
        TransformerBlock& B = g_model.blocks[b];
        BlockProbe& bp = P.blocks[b];
        for (int t = 0; t < L; t++) B.ln1.forward(&x[t * D], &n1[t * D]);
        std::vector<float> aw;
        B.attn.forward(n1.data(), L, ao.data(), aw);
        for (int i = 0; i < ts; i++) res[i] = x[i] + B.attn_scale[i % D] * ao[i];
        for (int t = 0; t < L; t++) B.ln2.forward(&res[t * D], &n2[t * D]);
        for (int t = 0; t < L; t++) B.ffn.forward(&n2[t * D], &fo[t * D], fh);
        for (int i = 0; i < ts; i++) out[i] = res[i] + B.ffn_scale[i % D] * fo[i];

        double r_in = rmsp(x.data(), ts);
        double r_a = 0, r_f = 0;
        for (int i = 0; i < ts; i++) {
            double a = B.attn_scale[i % D] * ao[i];
            double f = B.ffn_scale[i % D] * fo[i];
            r_a += a * a; r_f += f * f;
        }
        r_a = std::sqrt(r_a / ts); r_f = std::sqrt(r_f / ts);
        bp.rms_in = r_in; bp.rms_attn = r_a; bp.rms_ffn = r_f;
        bp.rms_out = rmsp(out.data(), ts);
        bp.attn_ratio = (r_in > 1e-12) ? r_a / r_in : 0.0;
        bp.ffn_ratio  = (r_in > 1e-12) ? r_f / r_in : 0.0;

        modern::AttentionKit& k = B.attn.kit;
        double gsum = 0, gmin = 1e9;
        for (size_t i = 0; i < k.gval.size(); i++) { gsum += k.gval[i]; gmin = std::min(gmin, (double)k.gval[i]); }
        bp.gate_mean = k.gval.empty() ? 1.0 : gsum / k.gval.size();
        bp.gate_min  = k.gval.empty() ? 1.0 : gmin;

        // sink mass = 1 - Σ_j a_ij  (per head, per baris)
        double sm = 0; int cnt = 0;
        for (int h = 0; h < B.attn.num_heads; h++)
            for (int i = 0; i < L; i++) {
                double ssum = 0;
                for (int j = 0; j <= i; j++)
                    ssum += aw[(size_t)h * L * L + (size_t)i * L + j];
                sm += std::max(0.0, 1.0 - ssum); cnt++;
            }
        bp.sink_mass = cnt ? sm / cnt : 0.0;

        // fraksi pasangan yang menyentuh floor decay
        long fl = 0, tot = 0;
        if (k.use_forget && (int)k.csum.size() >= k.heads * L) {
            for (int h = 0; h < k.heads; h++)
                for (int i = 0; i < L; i++)
                    for (int j = MODERN_SINK_TOKENS; j <= i; j++) {
                        double df = (double)k.csum[(size_t)h * L + i] - k.csum[(size_t)h * L + j];
                        tot++; if (df <= -MODERN_DECAY_MAX) fl++;
                    }
        }
        bp.decay_floor_frac = tot ? (double)fl / tot : 0.0;

        // saturasi soft-cap (blok 0 saja; hemat waktu)
        if (deep_cap && b == 0 && k.use_softcap) {
            const float* xp = k.prepare(n1.data(), L);
            std::vector<float> q, kk, vv;
            B.attn._proj(xp, L, q, kk, vv);
            B.attn.apply_rope(q, kk, L, B.attn.head_dim, B.attn.num_heads, D);
            B.attn._qk_norm_fwd(q, kk, L);
            float invsd = 1.0f / std::sqrt((float)B.attn.head_dim);
            long sat = 0, tt = 0;
            for (int h = 0; h < B.attn.num_heads; h++)
                for (int i = 0; i < L; i++)
                    for (int j = 0; j <= i; j++) {
                        double raw = 0;
                        for (int d = 0; d < B.attn.head_dim; d++)
                            raw += (double)q[(size_t)i * D + h * B.attn.head_dim + d] *
                                   kk[(size_t)j * D + h * B.attn.head_dim + d];
                        raw *= invsd;
                        double der = modern::msoftcap_d((float)raw, MODERN_ATTN_LOGIT_CAP);
                        tt++; if (der < 0.5) sat++;
                    }
            bp.cap_sat_frac = tt ? (double)sat / tt : 0.0;
        }

        double as = 0, fs = 0, mx = 0;
        for (int d = 0; d < D; d++) {
            as += B.attn_scale[d]; fs += B.ffn_scale[d];
            mx = std::max(mx, (double)std::max(B.attn_scale[d], B.ffn_scale[d]));
        }
        bp.ls_attn_mean = as / D; bp.ls_ffn_mean = fs / D; bp.ls_max = mx;
        x = out;
    }

    // ---- [L3] PARITY GATE -------------------------------------------------
    // Hitung logit dari hidden state probe, lalu bandingkan dengan engine.
    // Selisih > 1e-5 berarti probe TIDAK sinkron (mis. pos_embed terlewat).
    {
        std::vector<float> fn(ts), plg((size_t)L * V), ref((size_t)L * V);
        for (int t = 0; t < L; t++) g_model.final_ln.forward(&x[t * D], &fn[t * D]);
        for (int t = 0; t < L; t++) {
            g_model.lm_head.forward(&fn[t * D], &plg[(size_t)t * V]);
            modern::LogitGuard::forward(&plg[(size_t)t * V], V);
        }
        std::vector<std::vector<float> > aaw2;
        g_model.forward(s.ids, L, ref.data(), aaw2);
        double md = 0.0;
        for (size_t i = 0; i < plg.size(); i++) {
            double d = std::fabs((double)plg[i] - (double)ref[i]);
            if (std::isfinite(d)) md = std::max(md, d);
        }
        if (md > g_probe_parity_maxdiff) g_probe_parity_maxdiff = md;
    }

    // fraksi parameter mentok clip + finite
    long at_clip = 0, tot = 0; double maxabs = 0;
    std::vector<std::vector<float>*> pool;
    pool.push_back(&g_model.embed);
    pool.push_back(&g_model.pos_embed);      // [L1] parameter R2 ikut diawasi
    pool.push_back(&g_model.lm_head.w); pool.push_back(&g_model.role_head.w);
    for (size_t b = 0; b < g_model.blocks.size(); b++) {
        TransformerBlock& B = g_model.blocks[b];
        pool.push_back(&B.attn.q_proj.w); pool.push_back(&B.attn.k_proj.w);
        pool.push_back(&B.attn.v_proj.w); pool.push_back(&B.attn.out_proj.w);
        pool.push_back(&B.ffn.fc1.w); pool.push_back(&B.ffn.fc2.w); pool.push_back(&B.ffn.gate.w);
        pool.push_back(&B.attn.kit.forget.w); pool.push_back(&B.attn.kit.gate.w);
    }
    for (size_t i = 0; i < pool.size(); i++) {
        const std::vector<float>& v = *pool[i];
        if (!vec_ok(v)) P.finite = false;
        for (size_t k = 0; k < v.size(); k++) {
            double a = std::fabs((double)v[k]);
            maxabs = std::max(maxabs, a);
            tot++; if (a >= WEIGHT_CLIP - 1e-4) at_clip++;
        }
    }
    P.clip_frac = tot ? (double)at_clip / tot : 0.0;
    P.max_abs_param = maxabs;

    // kalibrasi (ECE 10 bin) + rata-rata max-prob
    double bin_conf[10] = {0}, bin_acc[10] = {0}; long bin_n[10] = {0};
    double mp = 0; long mn = 0, below = 0;
    int n = std::min((int)g_dataset.size(), g_eval_cap);
    for (int i = 0; i < n; i++) {
        const Sample& sm = g_dataset[i];
        int Ls = sm.prefix_len;
        if (Ls <= 0) continue;
        std::vector<float> lg((size_t)Ls * V);
        std::vector<std::vector<float> > aaw;
        g_model.forward(sm.ids, Ls, lg.data(), aaw);
        for (int t = 0; t < Ls; t++) {
            const float* row = &lg[(size_t)t * V];
            double mx = row[0];
            for (int v = 1; v < V; v++) mx = std::max(mx, (double)row[v]);
            double sum = 0; int best = 0; double bs = row[0];
            for (int v = 0; v < V; v++) {
                sum += std::exp((double)row[v] - mx);
                if (row[v] > bs) { bs = row[v]; best = v; }
            }
            if (sum <= 0) continue;
            double conf = std::exp(bs - mx) / sum;
            int b2 = (int)std::min(9.0, std::max(0.0, conf * 10.0));
            bin_conf[b2] += conf;
            bin_acc[b2]  += (best == sm.targets[t]) ? 1.0 : 0.0;
            bin_n[b2]++;
            mp += conf; mn++;
            if (conf < GEN_MIN_CONFIDENCE) below++;
        }
    }
    double ece = 0;
    for (int i = 0; i < 10; i++)
        if (bin_n[i]) ece += (double)bin_n[i] / std::max(1L, mn) *
                             std::fabs(bin_conf[i] / bin_n[i] - bin_acc[i] / bin_n[i]);
    P.ece = ece;
    P.maxp_mean = mn ? mp / mn : 0.0;
    P.conf_below_gate = mn ? (double)below / mn : 0.0;
    return P;
}

