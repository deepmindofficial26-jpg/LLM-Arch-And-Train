// =============================================================================
//  §P2 — LEDGER BIAYA  [STE-3 Langkah 5 / §6.4]
// =============================================================================
static void level_cost_split() {
    ForceScope fs; EnvScope ev(2);
    double t = elapsed();
    TestResult r = mk("P.2", "train cost decomposition + residual");
    setup_for_stress(); reinit_model(); reset_optimizer();
    const int L = std::min(MAXLEN, 12);
    const int reps = g_quick ? 6 : 16;
    g_cost_last = cost_decompose(L, reps);
    g_cost_L1   = cost_probe_L1(reps);
    CostSplit C = g_cost_last;
    num(r, "L", L); num(r, "reps", reps);
    num(r, "measured_ms", C.measured_ms);
    num(r, "fwd_ms", C.fwd_ms);
    num(r, "recompute_ms", C.recompute_ms);
    num(r, "grad_math_ms", C.grad_math_ms);
    num(r, "optimizer_ms", C.optimizer_ms);
    num(r, "predicted_ms", C.predicted_ms);
    num(r, "residual_ms", C.residual_ms);
    num(r, "residual_pct", C.residual_pct);
    num(r, "opt_elem_per_step", (double)C.mult.opt_elem_per_step);
    num(r, "L1_fwd_ms", g_cost_L1.fwd_ms);
    num(r, "L1_train_ms", g_cost_L1.train_ms);
    num(r, "L1_ratio", g_cost_L1.ratio);
    double opt_share = (C.measured_ms > 1e-9) ? 100.0 * C.optimizer_ms / C.measured_ms : 0.0;
    double rec_share = (C.measured_ms > 1e-9) ? 100.0 * C.recompute_ms / C.measured_ms : 0.0;
    num(r, "optimizer_pct", opt_share); num(r, "recompute_pct", rec_share);
    double ar = std::fabs(C.residual_pct);
    r.status = (ar < 10.0) ? ST_PASS : ((ar <= 20.0) ? ST_WARN : ST_FAIL);
    if (ar > 20.0) r.fail = 1;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "opt=%.0f%% recomp=%.0f%% resid=%.1f%% | L1 ratio=%.2f",
                  opt_share, rec_share, C.residual_pct, g_cost_L1.ratio);
    r.detail = buf;
    if (ar > 20.0)
        g_rep.findings.push_back("P.2: residu model biaya >20% — komponen tak terjelaskan dominan. Jangan menuduh allocator/optimizer sebelum residu ditutup.");
    if (g_cost_L1.ratio > 8.0)
        g_rep.findings.push_back("P.2-L1: rasio train/fwd pada L=1 TETAP tinggi -> biaya per-token (optimizer+linear) dominan, bukan recompute atensi.");
    else if (g_cost_L1.ratio > 0.0 && g_cost_L1.ratio < 5.0)
        g_rep.findings.push_back("P.2-L1: rasio train/fwd pada L=1 rendah -> recompute atensi dominan pada L penuh.");
    finish(r, t);
}

static void level_alloc_attrib() {
    ForceScope fs; EnvScope ev(2);
    double t = elapsed();
    TestResult r = mk("P.3", "allocation attribution by size fingerprint");
    setup_for_stress(); reinit_model(); reset_optimizer();
    const int L = std::min(MAXLEN, 12);
    std::vector<AllocOwner> owners = alloc_calibrate(L);
    Sample s = make_probe_sample(distinct_ids(L));
    { AllocScope as; train_one(s, 0.0f); }
    std::vector<AllocBucket> h = alloc_histogram();
    unsigned long long tot = 0, amb = 0, un = 0;
    std::vector<unsigned long long> own(owners.size(), 0ULL);
    std::vector<unsigned long long> ownb(owners.size(), 0ULL);
    for (size_t i = 0; i < h.size(); i++) {
        tot += h[i].count;
        int hits = 0; size_t who = 0;
        for (size_t k = 0; k < owners.size(); k++) {
            for (size_t j = 0; j < owners[k].sizes.size(); j++) {
                if (owners[k].sizes[j] == h[i].bytes) { hits++; who = k; break; }
            }
        }
        if (hits == 1) {
            own[who]  += h[i].count;
            ownb[who] += h[i].count * (unsigned long long)h[i].bytes;
        } else if (hits > 1) {
            amb += h[i].count;
        } else {
            un += h[i].count;
        }
    }
    num(r, "L", L);
    num(r, "alloc_total", (double)tot);
    num(r, "ambiguous", (double)amb);
    num(r, "unattributed", (double)un);
    for (size_t k = 0; k < owners.size(); k++) {
        num(r, std::string("own.") + owners[k].name, (double)own[k]);
        num(r, std::string("bytes.") + owners[k].name, (double)ownb[k]);
    }
    FILE* f = std::fopen(sp("alloc_owners.json").c_str(), "w");
    if (f) {
        std::fprintf(f, "{\n  \"L\": %d,\n  \"total\": %llu,\n  \"owners\": [\n", L, tot);
        for (size_t k = 0; k < owners.size(); k++) {
            std::fprintf(f, "    {\"name\":\"%s\",\"calls\":%llu,\"bytes\":%llu,\"pct\":%.2f}%s\n",
                         owners[k].name.c_str(), own[k], ownb[k],
                         tot ? 100.0 * (double)own[k] / (double)tot : 0.0,
                         (k + 1 < owners.size()) ? "," : "");
        }
        std::fprintf(f, "  ],\n  \"ambiguous\": %llu,\n  \"unattributed\": %llu,\n  \"histogram\": [\n", amb, un);
        for (size_t i = 0; i < h.size(); i++) {
            std::fprintf(f, "    {\"bytes\":%zu,\"count\":%llu}%s\n",
                         h[i].bytes, h[i].count, (i + 1 < h.size()) ? "," : "");
        }
        std::fprintf(f, "  ]\n}\n");
        std::fclose(f);
    }
    double unfrac = tot ? (double)(un + amb) / (double)tot : 0.0;
    r.status = (unfrac < 0.25) ? ST_PASS : ST_WARN;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "%llu alokasi; tak teratribusi/ambigu %.0f%% (tabel: alloc_owners.json)",
                  tot, 100.0 * unfrac);
    r.detail = buf;
    if (unfrac >= 0.25)
        g_rep.findings.push_back("P.3: >25% alokasi tidak teratribusi unik - sidik jari ukuran bertabrakan; tabel pemilik belum boleh jadi dasar keputusan.");
    finish(r, t);
}

static void level_redundancy() {
    ForceScope fs; EnvScope ev(2);
    double t = elapsed();
    TestResult r = mk("P.4", "redundancy ledger (multiplicity vs need)");
    setup_for_stress(); reinit_model(); reset_optimizer();
    const int L = std::min(MAXLEN, 12);
    std::vector<RedundancyRow> rows = redundancy_ledger(L);
    double mx = 0; std::string wname = "-";
    for (size_t i = 0; i < rows.size(); i++) {
        num(r, rows[i].op + ".need",   rows[i].need);
        num(r, rows[i].op + ".actual", rows[i].actual);
        num(r, rows[i].op + ".ratio",  rows[i].ratio);
        num(r, rows[i].op + ".ratio_defined", rows[i].defined ? 1 : 0);
        if (rows[i].defined && rows[i].ratio > mx) { mx = rows[i].ratio; wname = rows[i].op; }
    }
    num(r, "L", L); num(r, "max_ratio", mx);
    r.status = (mx <= 1.2) ? ST_PASS : ((mx <= 1.5) ? ST_WARN : ST_FAIL);
    if (mx > 1.5) r.fail = 1;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "rasio maksimum %.2f pada %s (multiplisitas ANALITIK)", mx, wname.c_str());
    r.detail = buf;
    if (mx > 1.5)
        g_rep.findings.push_back("P.4: multiplisitas > 1.5x kebutuhan pada " + wname + " -> pekerjaan diulang, bukan pekerjaan lambat.");
    finish(r, t);
}

