// =============================================================================
//  §F LOOP TRAINING CERMIN (mirror spok_train_converge)
// =============================================================================
//  DELTA yang disengaja (didokumentasikan agar hasil bisa ditafsirkan):
//   D1 metric best/target = acc_window (keputusan pengguna), bukan acc_all
//   D2 tidak ada ekspor BIN / tulis training_stats.json (sandbox)
//   D3 subsampling sampel per epoch (budget waktu)
//   D4 tambahan counter restores/restarts/unhealthy + kurva
//  Selain itu IDENTIK: warmup, cosine+warm-restart, cycle_amp, patience,
//  oversampling, seed shuffle (42+epoch*7777), snapshot_save/load, health check,
//  dan deteksi wrong-sample via predict_ok (metrik host).
// =============================================================================
static TrainOut train_mirror(const TrainCfg& C) {
    TrainOut O;
    double t_start = elapsed();
    int n = dataset_size();
    if (n <= 0 || g_tokenizer.id2word.empty()) { O.seconds = elapsed() - t_start; return O; }

    std::vector<int> pool;
    int cap = (C.max_samples > 0) ? std::min(n, C.max_samples) : n;
    if (cap < 1) cap = 1;
    for (int i = 0; i < cap; i++) pool.push_back((int)((long long)i * n / cap));

    int epochs_no_improve = 0, cycle_start = 0;
    float cycle_amp = 1.0f;
    double best = 0.0, best_all = 0.0;
    const int ecap = train_eval_cap();

    {
        AccDecomp a = eval_train(ecap);
        best = C.window_metric ? a.acc_window() : a.acc_all();
        best_all = a.acc_all();
        snapshot_save();
        O.win_curve.push_back(a.acc_window());
        O.all_curve.push_back(a.acc_all());
        O.last_window = a.acc_window(); O.last_all = a.acc_all();
    }

    std::vector<float> qprev = g_model.blocks.empty() ? std::vector<float>()
                                                      : g_model.blocks[0].attn.q_proj.w;

    for (int epoch = 0; epoch < C.max_epochs; epoch++) {
        if ((g_train_deadline > 0.0 && elapsed() > g_train_deadline)) break;

        float lr;
        if (epoch < WARMUP_EPOCHS) {
            lr = LR_WARM_START + (LR_INITIAL - LR_WARM_START) * ((float)epoch / WARMUP_EPOCHS);
        } else {
            int cs = std::max(cycle_start, WARMUP_EPOCHS);
            int span = std::max(1, C.max_epochs - cs);
            float prog = clampf((float)(epoch - cs) / span, 0.f, 1.f);
            float base = LR_INITIAL * cycle_amp;
            lr = LR_COSINE_MIN + (base - LR_COSINE_MIN) * 0.5f *
                 (1.0f + std::cos(3.14159265358979f * prog));
        }
        lr = std::max(lr, LR_COSINE_MIN) * C.lr_mult;

        std::vector<int> wrong;
        for (size_t i = 0; i < pool.size(); i++)
            if (!predict_ok(ds_get(pool[i]))) wrong.push_back(pool[i]);
        std::mt19937 rng(C.seed + epoch * 7777);
        std::shuffle(wrong.begin(), wrong.end(), rng);

        {   // [Poin 3] fase oversampling salah
            AllocScope as; double t0 = now_ms();
            for (size_t i = 0; i < wrong.size(); i++) {
                probe_train_one(ds_get(wrong[i]), lr * C.oversample, C.role_mult);
                g_perf.train_tokens += (unsigned long long)ds_get(wrong[i]).prefix_len;
            }
            g_perf.train_ms    += now_ms() - t0;
            g_perf.train_calls += (unsigned long long)wrong.size();
            g_perf.alloc_calls += as.calls();
            g_perf.alloc_bytes += as.bytes();
        }

        std::vector<int> all = pool;
        std::shuffle(all.begin(), all.end(), rng);
        {   // [Poin 3] fase lintasan penuh
            AllocScope as; double t0 = now_ms();
            for (size_t i = 0; i < all.size(); i++) {
                probe_train_one(ds_get(all[i]), lr, C.role_mult);
                g_perf.train_tokens += (unsigned long long)ds_get(all[i]).prefix_len;
            }
            g_perf.train_ms    += now_ms() - t0;
            g_perf.train_calls += (unsigned long long)all.size();
            g_perf.alloc_calls += as.calls();
            g_perf.alloc_bytes += as.bytes();
        }

        O.epochs_run = epoch + 1;

        if (!g_model.params_healthy()) {
            O.unhealthy++; O.fail = 1;
            snapshot_load(); O.restores++;
            epochs_no_improve++;
            if (epochs_no_improve >= C.patience) {
                epochs_no_improve = 0; cycle_start = epoch + 1;
                cycle_amp = std::max(cycle_amp * LR_RESTART_FACTOR, LR_RESTART_FLOOR);
                O.restarts++;
            }
            continue;
        }

        // [Poin 2] Evaluasi berkala. Gradien TIDAK berubah; hanya frekuensi ukur.
        // patience dihitung per-EVALUASI, bukan per-epoch (delta terdokumentasi).
        bool last_epoch = (epoch + 1 == C.max_epochs);
        bool do_eval = (g_eval_every <= 1) || last_epoch ||
                       (((epoch + 1) % g_eval_every) == 0);
        if (!do_eval) continue;

        AccDecomp a = eval_train(ecap);
        double acc = C.window_metric ? a.acc_window() : a.acc_all();
        O.last_window = a.acc_window(); O.last_all = a.acc_all();

        {
            double ls = 0; int ln = 0;
            int lim = std::min((int)pool.size(), 8);
            for (int i = 0; i < lim; i++) {
                double v = probe_objective(ds_get(pool[i]));
                if (std::isfinite(v)) { ls += v; ln++; }
            }
            O.last_loss = ln ? ls / ln : 0.0;
        }

        if (C.track_curve) {
            O.win_curve.push_back(a.acc_window());
            O.all_curve.push_back(a.acc_all());
            O.loss_curve.push_back(O.last_loss);
            Sample ps = make_probe_sample(distinct_ids(std::min(6, MAXLEN)));
            ModelProbe P = probe_model(ps, false);
            double gm = 0, sm = 0, ar = 0;
            for (size_t b = 0; b < P.blocks.size(); b++) {
                gm += P.blocks[b].gate_mean; sm += P.blocks[b].sink_mass; ar += P.blocks[b].attn_ratio;
            }
            size_t nb = std::max((size_t)1, P.blocks.size());
            O.gate_curve.push_back(gm / nb);
            O.sink_curve.push_back(sm / nb);
            O.attn_curve.push_back(ar / nb);
            double mv = 0;
            if (!qprev.empty() && !g_model.blocks.empty()) {
                const std::vector<float>& qn = g_model.blocks[0].attn.q_proj.w;
                if (qn.size() == qprev.size()) {
                    for (size_t i = 0; i < qn.size(); i++) { double d = qn[i] - qprev[i]; mv += d * d; }
                    qprev = qn;
                }
            }
            O.qmove_curve.push_back(std::sqrt(mv));
        }

        if (acc > best) {
            best = acc; best_all = a.acc_all();
            epochs_no_improve = 0;
            snapshot_save();
        } else {
            epochs_no_improve++;
            if (epochs_no_improve >= C.patience) {
                snapshot_load(); O.restores++;
                AccDecomp post = eval_train(ecap);
                double pa = C.window_metric ? post.acc_window() : post.acc_all();
                if (best > 1e-9 && pa < F4_KEEP_RATIO * best) O.fail = 4;
                epochs_no_improve = 0; cycle_start = epoch + 1;
                cycle_amp = std::max(cycle_amp * LR_RESTART_FACTOR, LR_RESTART_FLOOR);
                O.restarts++;
            }
        }

        if (best >= C.target) {
            O.reached = true; O.epochs_to_target = epoch + 1;
            snapshot_load();
            break;
        }
    }

    if (O.epochs_run > 0 && (double)O.restores > F7_RESTORE_RATIO * O.epochs_run) O.fail = 7;
    O.best = best; O.best_all = best_all;
    {
        AccDecomp a = eval_train(ecap);
        O.last_window = a.acc_window(); O.last_all = a.acc_all();
    }
    O.seconds = elapsed() - t_start;
    return O;
}
