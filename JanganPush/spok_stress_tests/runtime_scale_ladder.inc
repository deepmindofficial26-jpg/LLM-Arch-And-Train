// =============================================================================
//  §S — TANGGA SKALA RUNTIME  [Poin 5]
//  Tier WAJIB. Enam rung; invarian diukur lintas rung lalu diekstrapolasi.
//  Semua rung memakai reinit_scaled() -> TIDAK menyentuh serialisasi biner.
// =============================================================================
struct LadderRow {
std::string name;
int d, h, nb, fd, L;
long ds_n;
double fd_rel, sink, attn, rms_growth, step_ratio, ms_fwd, gap;
bool ok;
// [STE-3 §3.3/§3.4] field baru
long ncore;
double attn_first, attn_last, alloc_fwd;
bool has_holdout;
LadderRow() : d(0), h(0), nb(0), fd(0), L(0), ds_n(0),
fd_rel(-1), sink(0), attn(0), rms_growth(0),
step_ratio(0), ms_fwd(0), gap(0), ok(false),
ncore(0), attn_first(0), attn_last(0), alloc_fwd(0), has_holdout(false) {}
};
static std::vector<LadderRow> g_ladder;

// FD murah: npos posisi x ndim kanal, atas dL/d(embedding).
static float ladder_fd(int L, int npos, int ndim) {
    std::vector<int> ids = distinct_ids(L);
    std::unordered_set<int> seen(ids.begin(), ids.end());
    if ((int)seen.size() != L) return -1.f;
    Sample s = make_probe_sample(ids);
    if (!std::isfinite(probe_objective(s))) return -1.f;
    reset_optimizer();
    train_one(s, 0.0f);
    const float omb = 1.0f - ADAM_BETA1;
    int D = g_model.dim;
    float worst = 0.f;
    for (int t = 0; t < npos && t < L; t++) {
        for (int d = 0; d < ndim && d < D; d++) {
            size_t idx = (size_t)ids[t] * D + d;
            float ana = g_model.m_embed[idx] / omb;
            float old = g_model.embed[idx];
            g_model.embed[idx] = old + FD_EPS_EMBED; double lp = probe_objective(s);
            g_model.embed[idx] = old - FD_EPS_EMBED; double lm = probe_objective(s);
            g_model.embed[idx] = old;
            float num = (float)((lp - lm) / (2.0 * FD_EPS_EMBED));
            float rel = std::fabs(ana - num) / (1.f + std::fabs(ana));
            if (std::isfinite(rel)) worst = std::max(worst, rel);
        }
    }
    return worst;
}

// ||delta w|| / ||w|| untuk q_proj blok 0 setelah satu langkah lr nyata.
static double ladder_step_ratio(const Sample& s, float lr) {
    if (g_model.blocks.empty()) return 0.0;
    reset_optimizer();
    std::vector<float> w0 = g_model.blocks[0].attn.q_proj.w;
    train_one(s, lr);
    const std::vector<float>& w1 = g_model.blocks[0].attn.q_proj.w;
    if (w0.size() != w1.size()) return 0.0;
    double dn = 0, wn = 0;
    for (size_t i = 0; i < w1.size(); i++) {
        double dd = (double)w1[i] - w0[i];
        dn += dd * dd; wn += (double)w0[i] * w0[i];
    }
    return (wn > 1e-12) ? std::sqrt(dn) / std::sqrt(wn) : 0.0;
}

static void level_ladder() {
    ForceScope fs;
    g_ladder.clear();

    const int ds_small = std::max(8, DIM / 2);
    const int h_small  = std::max(1, GQA_HEADS / 2);
    const int nb_small = std::max(1, N_BLOCKS / 2);
    const int fd_small = std::max(8, FFN_DIM / 2);
    const int L8  = std::min(8,  MAXLEN);
    const int L12 = std::min(12, MAXLEN);

    struct RungDef { const char* name; int d, h, nb, fd, L, ds; };
    RungDef rd[6] = {
        { "S0_small_shallow", ds_small, h_small, nb_small, fd_small, L8,  0 },
        { "S1_small_deep",    ds_small, h_small, N_BLOCKS, fd_small, L8,  0 },
        { "S2_wide_shallow",  DIM, GQA_HEADS, nb_small, FFN_DIM, L12, 0 },
        { "S3_wide_deep",     DIM, GQA_HEADS, N_BLOCKS, FFN_DIM, L12, 0 },
        { "S4_long_synth",    DIM, GQA_HEADS, N_BLOCKS, FFN_DIM, MAXLEN, 1 },
        { "S5_long_real",     DIM, GQA_HEADS, N_BLOCKS, FFN_DIM, MAXLEN, 2 }
    };

    for (int k = 0; k < 6; k++) {
        double t = elapsed();
        TestResult r = mk(std::string("S.") + rd[k].name, "scaling ladder rung");
        LadderRow row; row.name = rd[k].name;
        row.d = rd[k].d; row.h = rd[k].h; row.nb = rd[k].nb; row.fd = rd[k].fd; row.L = rd[k].L;

        if (!scale_valid(rd[k].d, rd[k].h, rd[k].nb, rd[k].fd)) {
            r.status = ST_SKIP;
            r.detail = "kombinasi skala tidak valid untuk config ini";
            finish(r, t); continue;
        }

        if (rd[k].ds == 0) setup_fallback();
        else if (rd[k].ds == 1) {
            int words = MAXLEN + 4;
            setup_split(gen_sentences(60, words, 120, 4242), 0.8);
        } else {
            // [D8] hold-out NYATA per-kalimat, bukan jendela tumpang tindih
            std::vector<std::vector<std::string> > real = read_dataset_folder();
            if (real.size() >= 4) setup_split(real, 0.8);
            else setup_split(gen_sentences(80, MAXLEN + 4, 120, 5150), 0.8);
        }

        reinit_scaled(rd[k].d, rd[k].h, rd[k].nb, rd[k].fd);
        reset_optimizer();
        row.ds_n = dataset_size();

        Sample s = make_probe_sample(distinct_ids(rd[k].L));

        // (1) fidelitas gradien
        row.fd_rel = ladder_fd(rd[k].L, 2, 8);

        // (2) throughput
        double f_ms = 0;
        const int REPS = g_quick ? 4 : 10;
        for (int i = 0; i < REPS; i++) f_ms += perf_forward(s).ms;
        row.ms_fwd = f_ms / REPS;

        // (3) skala-invariansi optimizer
        row.step_ratio = ladder_step_ratio(s, LR_INITIAL);

        // (4) latihan singkat + gap generalisasi
        int old_every = g_eval_every; g_eval_every = 5;
        TrainCfg C;
        C.max_epochs = g_quick ? 4 : 10;
        C.max_samples = 16; C.target = 1.01f; C.window_metric = true;
        TrainOut O = train_mirror(C);
        g_eval_every = old_every;
        AccDecomp at = eval_train(64);
        if (!g_evalset.empty()) {
            AccDecomp ho = eval_holdout(64);
            row.gap = at.acc_window() - ho.acc_window();
        }

        // (5) kesehatan atensi & pertumbuhan residual
        ModelProbe P = probe_model(s, false);
        double sm = 0, ar = 0;
        for (size_t b = 0; b < P.blocks.size(); b++) { sm += P.blocks[b].sink_mass; ar += P.blocks[b].attn_ratio; }
        size_t nbp = std::max((size_t)1, P.blocks.size());
        row.sink = sm / nbp; row.attn = ar / nbp;
        if (!P.blocks.empty() && P.blocks.front().rms_in > 1e-12)
            row.rms_growth = P.blocks.back().rms_out / P.blocks.front().rms_in;
            row.ncore = (long)core_param_count();
            row.has_holdout = !g_evalset.empty();
        if (!P.blocks.empty()) {
            row.attn_first = P.blocks.front().attn_ratio;
            row.attn_last  = P.blocks.back().attn_ratio;
        }
        { PerfSample pf = perf_forward(s); row.alloc_fwd = (double)pf.alloc_calls; }
        num(r, "N_core", (double)row.ncore);
        num(r, "attn_first", row.attn_first);
        num(r, "attn_last", row.attn_last);
        num(r, "alloc_per_fwd", row.alloc_fwd);
        num(r, "has_holdout", row.has_holdout ? 1 : 0);

        row.ok = true;

        num(r, "d", row.d); num(r, "heads", row.h); num(r, "nb", row.nb);
        num(r, "fd", row.fd); num(r, "L", row.L); num(r, "dataset_n", (double)row.ds_n);
        num(r, "grad_max_rel", row.fd_rel);
        num(r, "ms_per_fwd", row.ms_fwd);
        num(r, "step_ratio", row.step_ratio);
        num(r, "sink_mass", row.sink);
        num(r, "attn_ratio", row.attn);
        num(r, "rms_growth", row.rms_growth);
        num(r, "train_window", at.acc_window());
        num(r, "gap", row.gap);
        num(r, "epochs", O.epochs_run);

        bool bad = (row.fd_rel > FD_TOL) || (O.fail != 0);
        r.status = bad ? ST_FAIL : ST_PASS;
        if (bad && row.fd_rel > FD_TOL) r.fail = 3;
        else if (bad) r.fail = O.fail;
        char buf[224];
        std::snprintf(buf, sizeof(buf),
                      "d%d/h%d/nb%d/fd%d L%d n=%ld rel=%.4g sink=%.3f attn=%.3f rms=%.2f",
                      row.d, row.h, row.nb, row.fd, row.L, row.ds_n,
                      row.fd_rel, row.sink, row.attn, row.rms_growth);
        r.detail = buf;
        g_ladder.push_back(row);
        finish(r, t);
    }

    // ---- analisis tren lintas rung -------------------------------------
    double t = elapsed();
    TestResult r = mk("S.trend", "cross-rung invariant trends");
    int nbad = 0;
    for (size_t i = 0; i < g_ladder.size(); i++)
        if (g_ladder[i].ok && g_ladder[i].fd_rel > FD_TOL) nbad++;
    num(r, "rungs", (double)g_ladder.size());
    num(r, "grad_violations", nbad);

    // kedalaman: S0 vs S1
    // [D6] kedalaman di DUA lebar, memakai RASIO (bukan selisih absolut)
    if (g_ladder.size() >= 4) {
        const int pairs[2][2] = { {0,1}, {2,3} };
        const char* pn[2] = { "small", "wide" };
        for (int p = 0; p < 2; p++) {
            int a = pairs[p][0], b = pairs[p][1];
            if (!g_ladder[a].ok || !g_ladder[b].ok) continue;
            double ra = g_ladder[a].rms_growth, rb = g_ladder[b].rms_growth;
            double aa = g_ladder[a].attn,       ab = g_ladder[b].attn;
            double rms_ratio  = (ra > 1e-12) ? rb / ra : 0.0;
            double attn_ratio = (aa > 1e-12) ? ab / aa : 0.0;
            int db = std::max(1, g_ladder[b].nb - g_ladder[a].nb);
            double rate = (rms_ratio > 1e-12) ? std::log(rms_ratio) / db : 0.0;
            char k1[48], k2[48], k3[48];
            std::snprintf(k1, sizeof(k1), "depth_%s_rms_ratio", pn[p]);
            std::snprintf(k2, sizeof(k2), "depth_%s_attn_ratio", pn[p]);
            std::snprintf(k3, sizeof(k3), "depth_%s_lograte_per_block", pn[p]);
            num(r, k1, rms_ratio); num(r, k2, attn_ratio); num(r, k3, rate);
            if (rms_ratio > 3.0) {
                char fb[224];
                std::snprintf(fb, sizeof(fb),
                   "S-depth[%s]: rms_growth x%.2f saat nb %d->%d (laju %.3f/blok). Bahaya presisi bila diperdalam.",
                    pn[p], rms_ratio, g_ladder[a].nb, g_ladder[b].nb, rate);
                g_rep.findings.push_back(fb);
            }
            // [ledger klaim] attn_ratio turun BUKAN bukti atensi mati bila rms naik
            if (attn_ratio < 0.8 && rms_ratio > 1.0) {
                char fb[224];
                std::snprintf(fb, sizeof(fb),
                    "S-depth[%s]: attn_ratio x%.2f tetapi rms x%.2f -> kontribusi ABSOLUT x%.2f (bukan atensi mati).",
                    pn[p], attn_ratio, rms_ratio, attn_ratio * rms_ratio);
                g_rep.findings.push_back(fb);
            }
        }
    }
    // [D7] panjang: proyeksi dijepit; slope<=0 dinyatakan "tak ada tren"
    if (g_ladder.size() >= 5 && g_ladder[3].ok && g_ladder[4].ok) {
        int L0 = g_ladder[3].L, L1 = g_ladder[4].L;
        double s0 = g_ladder[3].sink, s1 = g_ladder[4].sink;
        num(r, "len_sink_lo", s0); num(r, "len_sink_hi", s1);
        if (L1 > L0) {
            double slope = (s1 - s0) / (double)(L1 - L0);
            num(r, "sink_slope_per_token", slope);
            if (slope <= 0.0) {
                num(r, "sink_projected_at_L64", s1);
                g_rep.findings.push_back("S-length: slope sink <= 0 -> TIDAK ADA tren naik; ekstrapolasi linear tidak berlaku. Proyeksi dijepit ke nilai terukur.");
            } else {
                double proj = s1 + slope * (64.0 - L1);
                proj = std::max(0.0, std::min(1.0, proj));
                num(r, "sink_projected_at_L64", proj);
                if (proj > 0.60)
                    g_rep.findings.push_back("S-length: proyeksi sink L=64 > 0.60 -> perbaiki sink SEBELUM membesarkan MAXLEN.");
            }
        }
    }
    // [D8] data: gap hanya sah bila hold-out ADA
    if (g_ladder.size() >= 6 && g_ladder[4].ok && g_ladder[5].ok) {
        num(r, "gap_synth", g_ladder[4].gap);
        if (g_ladder[5].has_holdout) {
            num(r, "gap_real", g_ladder[5].gap);
            if (g_ladder[5].gap > 0.25)
                g_rep.findings.push_back("S-data: gap train-holdout >0.25 pada data nyata.");
        } else {
            g_rep.findings.push_back("S-data: hold-out nyata TIDAK tersedia -> gap_real tidak terukur (bukan nol).");
        }
    }
    // skala-invariansi optimizer (rasio)
    if (g_ladder.size() >= 4 && g_ladder[1].ok && g_ladder[3].ok) {
        double a = g_ladder[1].step_ratio, b = g_ladder[3].step_ratio;
        double ratio = (a > 1e-12) ? b / a : 0.0;
        num(r, "step_ratio_wide_over_small", ratio);
        if (ratio > 2.0 || (ratio > 0 && ratio < 0.5))
            g_rep.findings.push_back("S-optimizer: ||dw||/||w|| berubah >2x saat d naik -> LR perlu aturan transfer, bukan tebakan.");
    }
    r.status = (nbad > 0) ? ST_FAIL : ST_PASS;
    if (nbad > 0) r.fail = 3;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "%d rung diukur, %d pelanggaran fidelitas gradien",
                  (int)g_ladder.size(), nbad);
    r.detail = buf;
    finish(r, t);

    reinit_model();
    reset_optimizer();
}

