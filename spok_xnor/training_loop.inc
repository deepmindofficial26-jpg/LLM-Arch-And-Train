// =========================================================
// TRAINING LOOP
// =========================================================
EXPORT int spok_train_converge(float target_acc, int max_epochs, int start_epoch = 0) {
    if (g_tokenizer.id2word.empty()) return -1;
    if (dataset_size() <= 0) return -2;

    // [CKPT] Entry check — flag mungkin sudah ter-set dari Ctrl+C sebelumnya
    if (g_ctrl_c_pressed) {
        printf("[SIGINT] Ctrl+C terdeteksi saat entry training — keluar tanpa training\n");
        return 0;
    }

    bool resumed = (start_epoch > 0 && !g_stats_history.empty());
    if (resumed) {
        printf("[TRAIN] Resume dari epoch %d | target %.1f%% | max %d\n",
               start_epoch, target_acc * 100, max_epochs);
    } else {
        printf("[TRAIN] Baru | target %.1f%% | max %d epochs\n",
               target_acc * 100, max_epochs);
        g_stats_history.clear();
        g_stats_last_epoch = -1;
    }
    g_train_start = std::chrono::steady_clock::now();

    int epoch = start_epoch;
    int epochs_no_improve = 0;
    const int PATIENCE_LIMIT = PATIENCE;
    float best = 0.0f;
    float cycle_amp = 1.0f;
    int cycle_start = 0;

    float last_acc = 0.0f, last_lr = 0.0f, last_loss = 0.0f, last_ppl = 0.0f;
    int last_c = 0, last_w = 0, last_wrong = 0;

    // [OBS] diagnostics: distinguish baseline spike from genuine learning.
    float baseline_acc = 0.0f, peak_acc = 0.0f, last_val_acc = 0.0f;
    int peak_epoch = 0;
    int tr_s = 0, tr_e = 0, va_s = 0, va_e = 0;
    split_dataset_idx(tr_s, tr_e, va_s, va_e);
    int tr_n = tr_e - tr_s, va_n = va_e - va_s;
    printf("[OBS] train=%d samples, val=%d samples (80/20 split, index-based)\n", tr_n, va_n);

    // [MOE] anomaly detector init (silent — info sudah ada di [CONFIG])
    if (MOE_ENABLE) {
        g_moe_anomaly.enabled = true;
        g_moe_anomaly.epochs_since_moe = 0;
    }

    if (resumed) {
        // [RESUME] Restore best & state from checkpoint
        best = g_resume_meta.best_acc;
        if (!g_stats_history.empty()) {
            const auto& lh = g_stats_history.back();
            last_acc = lh.accuracy;
            last_val_acc = lh.val_accuracy;
            last_loss = lh.loss;
            last_ppl = lh.perplexity;
            last_c = lh.correct;
            last_w = lh.wrong;
            last_wrong = lh.wrong_count;
        }
        peak_acc = best;
        baseline_acc = best;
        peak_epoch = g_resume_meta.best_epoch;
        snapshot_save();  // snapshot from current loaded weights
        printf("[RESUME] Best acc=%.2f%% | last: acc=%.2f%% loss=%.4f | history=%zu epochs\n",
               best * 100, last_acc * 100, last_loss, g_stats_history.size());
        // [MOE] baseline for anomaly detection (already trained, use current state)
        if (MOE_ENABLE) {
            g_moe_anomaly.baseline_loss = last_loss;
            g_moe_anomaly.baseline_acc = last_acc;
        }
        // [EDGE] Kalau target LEBIH RENDAH dari best_acc (mis. resume --target 0.80 tapi best 0.90)
        // → exit langsung tanpa eval (hemat waktu)
        if (best >= target_acc) {
            printf("[RESUME] Best (%.2f%%) sudah >= target baru (%.2f%%) — tidak ada training\n",
                   best * 100, target_acc * 100);
            printf("[RESUME] Model siap. Kalau mau latih lebih lanjut, pakai --target %.2f\n",
                   best + 0.01f);
            return (int)(best * 10000);
        }
    } else {
        // [FRESH] Initial .bin + ckpt write SEBELUM baseline eval.
        if (!g_model.params_healthy()) {
            printf("[CKPT-AUTO] WARNING: params unhealthy at start — writing anyway\n");
        }
        spok_export_bin(BIN_PATH);
        write_checkpoint_meta(CHECKPOINT_META_PATH);
        printf("[CKPT-AUTO] Initial .bin + ckpt written before baseline eval\n");

        // [FRESH] Baseline eval — interruptible di setiap tahap
        auto ckpt_bail = [&](const char* stage) -> int {
            printf("[SIGINT] Ctrl+C saat %s — keluar (.bin + ckpt inisial sudah tersimpan)\n", stage);
            printf("[SIGINT] Resume berikutnya: ./spok_native --resume\n");
            return 0;
        };

        int c, w;
        if (g_ctrl_c_pressed) return ckpt_bail("setup");
        best = eval_all(c, w);
        if (g_ctrl_c_pressed) return ckpt_bail("baseline eval");

        int cv = 0, wv = 0;
        float val_acc = (va_n > 0) ? eval_range(cv, wv, va_s, va_e) : -1.0f;
        if (g_ctrl_c_pressed) return ckpt_bail("val eval");

        float gap = (va_n > 0) ? (best - val_acc) : -1.0f;
        float val_loss = (va_n > 0) ? compute_epoch_loss_range(va_s, va_e) : -1.0f;
        if (g_ctrl_c_pressed) return ckpt_bail("val loss");

        float loss = compute_epoch_loss();
        if (g_ctrl_c_pressed) return ckpt_bail("train loss");

        float ce = compute_epoch_ce_pure();
        if (g_ctrl_c_pressed) return ckpt_bail("perplexity");

        float ppl = (ce > 50.0f) ? std::exp(50.0f) : (std::isfinite(ce) ? std::exp(ce) : 0.0f);
        printf("[Init] baseline acc=%.2f%% (c=%d w=%d) val=%.2f%% gap=%.2f%% loss=%.4f vloss=%.4f ppl=%.4f\n",
               best * 100, c, w, val_acc * 100, gap * 100, loss, val_loss, ppl);
        baseline_acc = best;
        peak_acc = best;
        last_val_acc = (va_n > 0) ? val_acc : 0.0f;
        snapshot_save();
        write_training_stats(0, max_epochs, best, best, c, w, 0.0f, loss, ppl, 0, dataset_size(),
                             false, "", val_acc, gap, val_loss);
        last_acc = best; last_c = c; last_w = w; last_lr = 0.0f; last_loss = loss; last_ppl = ppl;
        last_wrong = dataset_size();
        if (MOE_ENABLE) {
            g_moe_anomaly.baseline_loss = loss;
            g_moe_anomaly.baseline_acc = best;
        }
    }

    // [CKPT] Local helper: save BIN + metadata
    auto save_checkpoint = [&]() {
        if (g_model.params_healthy()) spok_export_bin(BIN_PATH);
        write_checkpoint_meta(CHECKPOINT_META_PATH);
    };

    // [CKPT-AUTO] Wall-clock auto-save (default: 15 min). Controlled by
    // AUTO_SAVE_INTERVAL_SEC in spok_config.h. 0 = disabled.
    auto last_auto_save = std::chrono::steady_clock::now();
    auto maybe_auto_save = [&]() {
        if (AUTO_SAVE_INTERVAL_SEC <= 0) return;
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                           now - last_auto_save).count();
        if (elapsed >= AUTO_SAVE_INTERVAL_SEC) {
            auto ts = std::chrono::duration_cast<std::chrono::seconds>(
                          now - g_train_start).count();
            printf("[CKPT-AUTO] Auto-save at %lds (%.1f min), epoch %d\n",
                   (long)ts, ts / 60.0, epoch + 1);
            if (g_model.params_healthy()) spok_export_bin(BIN_PATH);
            write_checkpoint_meta(CHECKPOINT_META_PATH);
            last_auto_save = now;
        }
    };

    while (epoch < max_epochs) {
        // [MOE] reset epoch-level expert usage accumulator
        if (MOE_ENABLE) moe_reset_epoch_stats();

        // [CKPT] Ctrl+C check — save & exit at epoch boundary
        if (g_ctrl_c_pressed) {
            save_checkpoint();
            printf("[CHECKPOINT] Ctrl+C — saved at epoch %d, best=%.2f%%\n",
                   g_stats_last_epoch, best * 100);
            return (int)(best * 10000);
        }

        if (stop_flag_present()) {
            snapshot_load();
            save_checkpoint();  // [CKPT]
            printf("[SPOK] STOP REQUESTED via %s before epoch %d - best weights exported\n",
                   STOP_FLAG_PATH, epoch + 1);
            printf("[SPOK] Final best: %.2f%%\n", best * 100);
            write_training_stats(g_stats_last_epoch, max_epochs, last_acc, best,
                                 last_c, last_w, last_lr, last_loss, last_ppl,
                                 epochs_no_improve, last_wrong, true, "target");
            return (int)(best * 10000);
        }

        float lr;
        if (epoch < WARMUP_EPOCHS) {
            lr = LR_WARM_START + (LR_INITIAL - LR_WARM_START) * ((float)epoch / WARMUP_EPOCHS);
        } else {
            int cs = std::max(cycle_start, WARMUP_EPOCHS);
            int span = std::max(1, max_epochs - cs);
            float prog = clampf((float)(epoch - cs) / span, 0.0f, 1.0f);
            float base = LR_INITIAL * cycle_amp;
            lr = LR_COSINE_MIN + (base - LR_COSINE_MIN) * 0.5f * (1.0f + std::cos(3.14159265358979f * prog));
        }
        lr = std::max(lr, LR_COSINE_MIN);

        int n_dataset = dataset_size();
        size_t wrong_sz = 0;
        std::mt19937 rng(42 + epoch * 7777);

        // [1M-UPGRADE] wrong_indices scan is O(n) forward — skip for large datasets
        bool do_wrong_pass = (WRONG_SCAN_THRESHOLD > 0 && n_dataset <= WRONG_SCAN_THRESHOLD);

        if (do_wrong_pass) {
            std::vector<int> wrong_indices;
            for (int i = 0; i < n_dataset; i++) {
                if (!predict_ok(ds_get(i))) wrong_indices.push_back(i);
            }
            wrong_sz = wrong_indices.size();
            std::shuffle(wrong_indices.begin(), wrong_indices.end(), rng);
            int auto_save_counter_p1 = 0;
            for (int idx : wrong_indices) {
                if (g_ctrl_c_pressed) break;
                train_one(ds_get(idx), lr * 2.0f);
                if (++auto_save_counter_p1 % 100 == 0) maybe_auto_save();
            }
            if (g_ctrl_c_pressed) continue;
        } else {
            wrong_sz = (size_t)n_dataset / 10;  // estimated (not scanned)
        }

        // [1M-UPGRADE] sample training subset if dataset large
        int n_train = n_dataset;
        if (TRAIN_SAMPLE_PER_EPOCH > 0 && n_dataset > TRAIN_SAMPLE_PER_EPOCH)
            n_train = TRAIN_SAMPLE_PER_EPOCH;

        std::vector<int> all_idx(n_dataset);
        for (int i = 0; i < n_dataset; i++) all_idx[i] = i;
        std::shuffle(all_idx.begin(), all_idx.end(), rng);
        all_idx.resize(n_train);
        // [CKPT-AUTO] Update counter — call maybe_auto_save every 100 samples
        // to minimize clock overhead. Real trigger is wall-clock, not count.
        int auto_save_counter = 0;
        for (int idx : all_idx) {
            if (g_ctrl_c_pressed) break;
            train_one(ds_get(idx), lr);
            if (++auto_save_counter % 100 == 0) maybe_auto_save();
        }
        if (g_ctrl_c_pressed) continue;

        if (!g_model.params_healthy()) {
            printf("[Epoch %d] WARNING: params unhealthy after training -> restoring snapshot\n", epoch + 1);
            snapshot_load();
            epochs_no_improve++;
            if (epochs_no_improve >= PATIENCE_LIMIT) {
                epochs_no_improve = 0;
                cycle_start = epoch + 1;
                cycle_amp = std::max(cycle_amp * LR_RESTART_FACTOR, LR_RESTART_FLOOR);
            }
            epoch++;
            continue;
        }

        // [EVAL_INTERVAL] Decide whether to eval this epoch
        bool should_eval = (epoch < WARMUP_EPOCHS)                  // warmup
                        || ((epoch + 1) % EVAL_INTERVAL == 0)        // interval
                        || (epoch + 1 == max_epochs)                 // last
                        || (epoch == start_epoch);                   // first resumed

        if (!should_eval) {
            printf("[Epoch %d] (eval skipped, next at %% %d) lr=%.6f\n",
                   epoch + 1, EVAL_INTERVAL, lr);
            epoch++;
            continue;
        }

        int c, w;
        float acc = eval_all(c, w);
        int cv = 0, wv = 0;
        float val_acc = (va_n > 0) ? eval_range(cv, wv, va_s, va_e) : -1.0f;
        float gap = (va_n > 0) ? (acc - val_acc) : -1.0f;
        float val_loss = (va_n > 0) ? compute_epoch_loss_range(va_s, va_e) : -1.0f;
        // [PERF] Skip expensive loss/CE di epoch non-final — training_stats sudah
        // di-update dari eval_all. compute_epoch_loss & CE hanya untuk reporting.
        // [FIX] Hitung loss/CE jika dataset kecil (murah) atau epoch penting.
        // Sebelumnya cache-baru untuk dataset besar; sekarang harus hitung
        // juga untuk dataset kecil (biaya ~1s, tidak signifikan).
        bool compute_cheap = (n_dataset <= 1000);
        bool compute_epoch = (epoch + 1 == max_epochs)
                          || (epoch == start_epoch)
                          || (best > target_acc * 0.95f);
        float loss = last_loss;
        float ppl = last_ppl;
        if (compute_cheap || compute_epoch) {
            loss = compute_epoch_loss();
            float ce = compute_epoch_ce_pure();
            ppl = (ce > 50.0f) ? std::exp(50.0f) : (std::isfinite(ce) ? std::exp(ce) : 0.0f);
        }
        // [OBS] track peak epoch
        if (acc > peak_acc) { peak_acc = acc; peak_epoch = epoch + 1; }

        // [OBS] early warning di epoch 5 — deteksi overfit dini
        if (epoch + 1 == 5 && gap >= 0.15f) {
            printf("[EARLY-WARN] epoch 5 gap=%.2f%% — overfit dini. "
                   "Rekomendasi: aktifkan DROPOUT_ENABLE=true, tambah data, "
                   "atau turunkan LR.\n", gap * 100);
        }

        // [MOE] anomaly detection per epoch
        if (MOE_ENABLE) {
            std::vector<float> usage = moe_compute_usage();
            auto report = g_moe_anomaly.observe(loss, acc, usage);
            printf("[MOE-USE ep%d]", epoch + 1);
            for (int ei = 0; ei < MOE_EXPERTS; ei++) printf(" e%d=%.1f%%", ei, usage[ei] * 100);
            printf("\n");
            if (report.has_any()) {
                printf("[MOE-ANOMALY ep%d]\n%s", epoch + 1, report.details.c_str());
                printf("[MOE-ANOMALY] hint: if persists >10 epochs, consider MOE_ENABLE=false "
                       "(revert to dense) or tune MOE_LOAD_BALANCE_WEIGHT\n");
            }
        }

        if (acc > best) {
            best = acc;
            epochs_no_improve = 0;
            snapshot_save();
            save_checkpoint();  // [CKPT] BIN + meta when new best
            printf("[Epoch %d] acc=%.2f%% val=%.2f%% gap=%.2f%% (NEW BEST) c=%d w=%d lr=%.6f loss=%.4f ppl=%.4f wrong_samples=%zu/%d\n",
                   epoch + 1, acc * 100, val_acc * 100, gap * 100, c, w, lr, loss, ppl,
                   wrong_sz, n_dataset);
        } else {
            epochs_no_improve++;
            printf("[Epoch %d] acc=%.2f%% val=%.2f%% gap=%.2f%% (best %.2f%%) c=%d w=%d lr=%.6f loss=%.4f ppl=%.4f wrong=%zu\n",
                   epoch + 1, acc * 100, val_acc * 100, gap * 100, best * 100, c, w, lr, loss, ppl, wrong_sz);
            if (epochs_no_improve >= PATIENCE_LIMIT) {
                snapshot_load();
                epochs_no_improve = 0;
                cycle_start = epoch + 1;
                cycle_amp = std::max(cycle_amp * LR_RESTART_FACTOR, LR_RESTART_FLOOR);
                save_checkpoint();  // [CKPT] write meta even without new best
                printf("[Epoch %d] STAGNANT -> restored best %.2f%% (LR restart x%.2f)\n",
                       epoch + 1, best * 100, cycle_amp);
            } else {
                write_checkpoint_meta(CHECKPOINT_META_PATH);  // [CKPT] meta-only on steady epoch
            }
        }

        write_training_stats(epoch + 1, max_epochs, acc, best, c, w, lr, loss, ppl,
                             epochs_no_improve, (int)wrong_sz, false, "",
                             val_acc, gap, val_loss);
        last_acc = acc; last_c = c; last_w = w; last_lr = lr; last_loss = loss; last_ppl = ppl;
        last_wrong = (int)wrong_sz;
        last_val_acc = (va_n > 0) ? val_acc : 0.0f;
        if (best >= target_acc) {
            snapshot_load();
            save_checkpoint();  // [CKPT] final save
            printf("[SPOK v5.1-MSP2] TARGET %.2f%% reached at epoch %d - weights exported\n",
                   target_acc * 100, epoch + 1);
            printf("[SPOK v5.1-MSP2] Final best: %.2f%%\n", best * 100);
            write_training_stats(epoch + 1, max_epochs, best, best, c, w, lr, loss, ppl,
                                 0, 0, true, "target_acc", val_acc, gap, val_loss);
            printf("\n[Summary] baseline=%.2f%% peak=%.2f%%@ep%d final=%.2f%% val=%.2f%% best=%.2f%%\n",
                   baseline_acc * 100, peak_acc * 100, peak_epoch, last_acc * 100,
                   last_val_acc * 100, best * 100);
            printf("[Summary] peak-minus-final=%.2f%% — %s\n",
                   (peak_acc - last_acc) * 100,
                   ((peak_acc - last_acc) > 0.05f)
                       ? "penurunan >5%: likely overfit on small dataset"
                       : "stable (drop <=5%): learning, not just memorization");
            return (int)(best * 10000);
        }
        epoch++;
    }

    snapshot_load();
    save_checkpoint();  // [CKPT] final save
    printf("[SPOK v5.1-MSP2] Final best: %.2f%% (target %.2f%% tidak tercapai dalam %d epoch)\n",
           best * 100, target_acc * 100, max_epochs);
    write_training_stats(g_stats_last_epoch, max_epochs, last_acc, best,
                         last_c, last_w, last_lr, last_loss, last_ppl,
                         epochs_no_improve, last_wrong, true, "max_epochs",
                         last_val_acc, (va_n > 0) ? (last_acc - last_val_acc) : -1.0f,
                         (va_n > 0) ? compute_epoch_loss_range(va_s, va_e) : -1.0f);
    // [OBS] summary — separates initial spike from sustained learning
    printf("\n[Summary] baseline=%.2f%% peak=%.2f%%@ep%d final=%.2f%% val=%.2f%% best=%.2f%%\n",
           baseline_acc * 100, peak_acc * 100, peak_epoch, last_acc * 100,
           last_val_acc * 100, best * 100);
    printf("[Summary] peak-minus-final=%.2f%% — %s\n",
           (peak_acc - last_acc) * 100,
           ((peak_acc - last_acc) > 0.05f)
               ? "penurunan >5%: likely overfit on small dataset"
               : "stable (drop <=5%): learning, not just memorization");
    if (MOE_ENABLE) {
        std::vector<float> usage = moe_compute_usage();
        printf("[MOE-Summary] final expert usage: ");
        for (int ei = 0; ei < MOE_EXPERTS; ei++) printf("e%d=%.1f%% ", ei, usage[ei] * 100);
        printf("\n");
        if (g_moe_anomaly.epochs_since_moe > 0 && !g_moe_anomaly.baseline_loss) {
            printf("[MOE-Summary] no anomalies accumulated\n");
        }
    }
    return (int)(best * 10000);
}

} // extern "C"

