// =============================================================================
//  §L L5 — SKRINING INTERAKSI (flag runtime kit)
//  [A1] Basis dataset nyata + subsample
//  [A2] Generator Plackett-Burman 12-run diperbaiki:
//       gen[11] (Paley panjang-11) menggantikan gen[5] (yang periodik-5).
//       Menghasilkan 12 konfigurasi unik, bukan 6.
// =============================================================================
static void l5_run(const bool f[5], int epochs, TestResult& r) {
    setup_for_stress(); reinit_model(); reset_optimizer();     // [A1]
    apply_kit_flags(f[0], f[1], f[2], f[3], f[4]);
    TrainCfg C;
    C.max_epochs = epochs;
    C.max_samples = stress_max_samples();                      // [A1]
    C.target = 1.01f; C.window_metric = true;
    TrainOut O = train_mirror(C);
    AccDecomp a = eval_train();
    Sample ps = make_probe_sample(distinct_ids(std::min(6, MAXLEN)));
    ModelProbe P = probe_model(ps, false);
    double gm = 0, sm = 0, ar = 0;
    for (size_t b = 0; b < P.blocks.size(); b++) {
        gm += P.blocks[b].gate_mean; sm += P.blocks[b].sink_mass; ar += P.blocks[b].attn_ratio;
    }
    size_t nb = std::max((size_t)1, P.blocks.size());
    num(r, "forget", f[0] ? 1 : 0); num(r, "sink", f[1] ? 1 : 0);
    num(r, "headgate", f[2] ? 1 : 0); num(r, "softcap", f[3] ? 1 : 0);
    num(r, "tokenshift", f[4] ? 1 : 0);
    num(r, "acc_window", a.acc_window()); num(r, "acc_all", a.acc_all());
    num(r, "gate_mean", gm / nb); num(r, "sink_mass", sm / nb);
    num(r, "attn_ratio", ar / nb); num(r, "restores", O.restores);
    num(r, "epochs", O.epochs_run);
    r.status = (O.fail == 0 && g_model.params_healthy()) ? ST_PASS : ST_FAIL;
    r.fail = O.fail;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "F%d%d%d%d%d win=%.3f all=%.3f gate=%.2f sink=%.2f",
                  f[0] ? 1 : 0, f[1] ? 1 : 0, f[2] ? 1 : 0, f[3] ? 1 : 0, f[4] ? 1 : 0,
                  a.acc_window(), a.acc_all(), gm / nb, sm / nb);
    r.detail = buf;
}

static void level5() {
    // [A2] Plackett-Burman 12-run: generator Paley panjang 11 (bukan 5).
    // Generator: (+ + - + + + - - - + -)
    // Siklik shift 0..10 → 11 baris unik; baris 11 = all-minus (legacy baseline).
    // Terverifikasi: 5 kolom pertama memberi 12 pola berbeda, balance ±6 per kolom.
    const int gen[11] = { 1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1 };
    int design[12][5];
    for (int row = 0; row < 11; row++)
        for (int c = 0; c < 5; c++)
            design[row][c] = gen[(c + row) % 11];     // modulo 11, bukan 5
    for (int c = 0; c < 5; c++) design[11][c] = -1;   // baseline legacy

    // [T7] A/B TERJAMIN lebih dulu: menjawab "apakah MSP-1 membantu?" bahkan
    // bila budget habis sebelum PB12 selesai. Dua lengan, epoch identik.
    {
        ForceScope fs;
        double t = elapsed();
        TestResult r = mk("L5.ab.allon", "A/B guaranteed: all-on");
        bool f[5] = { true, true, true, true, true };
        l5_run(f, g_quick ? 10 : g_res.l5_epochs, r);
        finish(r, t);
    }
    {
        ForceScope fs;
        double t = elapsed();
        TestResult r = mk("L5.ab.legacy", "A/B guaranteed: legacy (all-off)");
        bool f[5] = { false, false, false, false, false };
        l5_run(f, g_quick ? 10 : g_res.l5_epochs, r);
        finish(r, t);
    }

    for (int row = 0; row < 12; row++) {
        char id[32]; std::snprintf(id, sizeof(id), "L5.pb%02d", row);
        if (env_over(4)) { skip(id, "PB screening (envelope E)"); continue; }
        double t = elapsed();
        TestResult r = mk(id, "PB screening");
        bool f[5];
        for (int c = 0; c < 5; c++) f[c] = (design[row][c] > 0);
        l5_run(f, g_quick ? 10 : g_res.l5_epochs, r);
        finish(r, t);
    }

    // [T8] all-on sudah dijalankan sebagai L5.ab.allon (tier terjamin) di atas.

    const char* pairname[2] = { "forget_x_sink", "headgate_x_softcap" };
    for (int p = 0; p < 2; p++) {
        for (int k = 0; k < 4; k++) {
            char id[48]; std::snprintf(id, sizeof(id), "L5.%s.%d", pairname[p], k);
            if (env_over(4)) { skip(id, "2x2 pair probe (envelope E)"); continue; }
            double t = elapsed();
            TestResult r = mk(id, "2x2 pair probe");
            bool f[5] = { false, false, false, false, false };
            bool a = (k & 1) != 0, b = (k & 2) != 0;
            if (p == 0) { f[0] = a; f[1] = b; f[3] = true; }
            else        { f[2] = a; f[3] = b; f[0] = true; }
            l5_run(f, g_quick ? 8 : g_res.pair_epochs, r);  
            finish(r, t);
        }
    }
    restore_kit_flags_from_config();
    g_rep.findings.push_back("L5 tidak dapat men-toggle LOGITGUARD runtime (konstanta compile-time); perlu build terpisah untuk ablation penuh.");
}

