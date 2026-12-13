// =========================================================
// NATIVE MAIN
// =========================================================
#ifndef EMSCRIPTEN
int main(int argc, char** argv) {
    // [CKPT] Parse command-line flags
    bool do_resume = false;
    float cli_target = TARGET_ACCURACY;
    int   cli_max_epochs = MAX_TRAIN_EPOCHS;
    std::string cli_prompt;   // [BPE-UPGRADE] --prompt "text"
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--resume") == 0 || strcmp(argv[i], "-r") == 0) {
            do_resume = true;
        } else if (strcmp(argv[i], "--target") == 0 && i + 1 < argc) {
            float v = std::atof(argv[++i]);
            if (v > 0.0f && v <= 1.0f) {
                cli_target = v;
                printf("[CLI] --target override: %.2f\n", cli_target);
            } else {
                printf("[CLI] WARN: --target '%s' invalid (harus 0.0 < x <= 1.0), pakai default %.2f\n",
                       argv[i], TARGET_ACCURACY);
            }
        } else if (strcmp(argv[i], "--max-epochs") == 0 && i + 1 < argc) {
            int v = std::atoi(argv[++i]);
            if (v > 0) {
                cli_max_epochs = v;
                printf("[CLI] --max-epochs override: %d\n", cli_max_epochs);
            } else {
                printf("[CLI] WARN: --max-epochs '%s' invalid (>0), pakai default %d\n",
                       argv[i], MAX_TRAIN_EPOCHS);
            }
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            cli_prompt = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: %s [OPTIONS]\n", argv[0]);
            printf("  --resume / -r         : resume dari checkpoint %s\n", CHECKPOINT_META_PATH);
            printf("  --target <float>      : target accuracy (default %.2f)\n", TARGET_ACCURACY);
            printf("  --max-epochs <int>    : max epoch (default %d)\n", MAX_TRAIN_EPOCHS);
            printf("  --prompt \"text\"     : generate dari prompt (skip training), pakai BIN sekarang\n");
            printf("  --help / -h           : tampilkan bantuan ini\n");
            return 0;
        }
    }

    // [CKPT] Install SIGINT handler (Ctrl+C)
    install_sigint_handler();

    if (do_resume) printf("[CKPT] Mode: --resume aktif\n");

    // [SILENT] Selftest — verbose=0 (per-layer silent), only print on FAILURE
    bool self_ok = modern::selftest(false);
    // [NOISE-FIX] MoE backward requires cache; selftest uses no-cache → skip
    int layer_fails = MOE_ENABLE ? 0 : spok_layer_selftest(0);
    if (!self_ok || layer_fails > 0) {
        printf("[WARN] Selftest GAGAL: gradient=%s | layer_fails=%d\n",
               self_ok ? "OK" : "FAIL", layer_fails);
    }

    remove(STOP_FLAG_PATH);
    spok_init();
    if (g_ctrl_c_pressed) {
        printf("[SIGINT] Ctrl+C — batalkan training sebelum dimulai (tidak ada checkpoint ditulis)\n");
        return 0;
    }

    // [STATS] Model config + total params only
    {
        size_t total = count_model_params();
        printf("[CONFIG] DIM=%d | N_BLOCKS=%d | FFN=%d | HEADS=%d | MAXLEN=%d | vocab=%d\n",
               DIM, N_BLOCKS, FFN_DIM, GQA_HEADS, MAXLEN, g_model.vocab_size);
        if (MOE_ENABLE) {
            printf("[CONFIG] FFN=MoE | experts=%d | top_k=%d\n", MOE_EXPERTS, MOE_TOP_K);
        } else {
            printf("[CONFIG] FFN=dense\n");
        }
        printf("[PARAMS] %zu (~%.2f M)\n", total, total / 1e6);
    }

    // [BPE-UPGRADE] --prompt mode: load BIN, generate, exit (no training)
    if (!cli_prompt.empty()) {
        // Try load BIN; fail loudly if not present (prompt mode requires trained model)
        if (spok_import_bin(BIN_PATH) != 0) {
            printf("[PROMPT] ERROR: tidak bisa load '%s'. Train dulu atau cek path.\n", BIN_PATH);
            return 1;
        }
        printf("[PROMPT] Model loaded. prompt=\"%s\"\n", cli_prompt.c_str());
        // Use KV-cache generate for speed
        std::vector<int> pids = g_tokenizer.tokenize(cli_prompt);
        if (pids.empty()) {
            printf("[PROMPT] ERROR: tokenize gagal\n");
            return 1;
        }
        int cap = std::max(1, samp_max_new_tokens());
        std::vector<int> gen(cap, 0);
        int n = spok_generate_kv(pids.data(), (int)pids.size(), gen.data(), cap);
        std::vector<int> out_ids(gen.begin(), gen.begin() + n);
        std::string text = g_tokenizer.decode_sequence(out_ids);
        printf("\n=== RESPONSE ===\n%s\n================\n", text.c_str());
        return 0;
    }

    // [CKPT] Resume path (explicit --resume flag)
    int start_epoch = 0;
    if (do_resume) {

        CheckpointMeta meta;
        if (!read_checkpoint_meta(CHECKPOINT_META_PATH, meta)) {
            printf("[RESUME] ERROR: tidak bisa baca '%s'. Pakai tanpa --resume untuk training baru.\n",
                   CHECKPOINT_META_PATH);
            return 1;
        }
        uint32_t cfg_hash = compute_config_hash();
        if (meta.config_hash != cfg_hash) {
            printf("[RESUME] ERROR: config hash mismatch (checkpoint=0x%08X, runtime=0x%08X)\n",
                   meta.config_hash, cfg_hash);
            printf("[RESUME] Konfigurasi model berubah — tidak bisa resume. Hapus --resume untuk training baru.\n");
            return 1;
        }
        if (meta.bin_version != BIN_VERSION_EFFECTIVE) {
            printf("[RESUME] ERROR: bin_version mismatch (checkpoint=%u, runtime=%u)\n",
                   meta.bin_version, BIN_VERSION_EFFECTIVE);
            return 1;
        }
        if (spok_import_bin(BIN_PATH) != 0) {
            printf("[RESUME] ERROR: gagal load BIN '%s'\n", BIN_PATH);
            return 1;
        }
        // Restore history
        g_stats_history = meta.history;
        g_stats_last_epoch = meta.epoch;
        g_resume_meta = meta;
        start_epoch = meta.epoch;
        printf("[RESUME] Loaded checkpoint: epoch=%d, best=%.2f%% (ep%d), history=%zu epochs\n",
               start_epoch, meta.best_acc * 100, meta.best_epoch,
               g_stats_history.size());
        // [MOE] Print expert usage history + replay anomalies dari checkpoint
        print_moe_history_summary(meta);
        replay_moe_anomalies_from_history(meta.history);
    }

    if (start_epoch > 0) {
        spok_train_converge(cli_target, cli_max_epochs, start_epoch);
    } else if (do_resume) {
        printf("[RESUME] Baseline belum selesai (epoch=0) — mulai fresh dengan weights saat ini\n");
        spok_train_converge(cli_target, cli_max_epochs);
    } else {
        // Fresh start: either load existing BIN or train new
        FILE* t = fopen(BIN_PATH, "rb");
        if (t) {
            fclose(t);
            if (spok_import_bin(BIN_PATH) != 0) {
                printf("[SPOK v5.1-MSP2] Bobot basi / vocab mismatch / versi bin lama -> retrain\n");
                spok_train_converge(cli_target, cli_max_epochs);
            }
        } else {
            spok_train_converge(cli_target, cli_max_epochs);
        }
    }

    int c, w; float acc = eval_all(c, w);
    float ppl = spok_perplexity();
    printf("\n[Final] Accuracy: %.2f%% (correct=%d wrong=%d) Perplexity: %.4f\n", acc * 100, c, w, ppl);

        // ============================================================
    // [DEMO 1] 3-token continuation (per user request — prompt >=3 token)
    // Expected: mostly deterministic (sub-sequence unik di dataset kecil)
    // ============================================================
    printf("\n[Demo 1] Continuation (3-token prompt, 2 runs each):\n");
    {
        int shown = 0;
        for (int i = 0; i < dataset_size() && shown < 3; i++) {
            const Sample& s = ds_get(i);
            if (s.prefix_len < 3) continue;
            std::vector<int> pids_demo(s.ids, s.ids + 3);
            std::string prompt_str = g_tokenizer.decode_sequence(pids_demo);
            printf("  Prompt: '%s'\n", prompt_str.c_str());
            int cap = std::max(1, samp_max_new_tokens());
            for (int run = 0; run < 2; run++) {
                std::vector<int> gen(cap, 0);
                int n = spok_generate(s.ids, 3, gen.data(), cap);
                std::vector<int> gen_ids(gen.begin(), gen.begin() + n);
                std::string out = g_tokenizer.decode_sequence(gen_ids);
                printf("    [run %d] %s\n", run + 1, out.c_str());
            }
            shown++;
        }
    }

    // ============================================================
    // [DEMO 2] 1-token variation (proof sampling non-deterministic)
    // Prompt = topik. 5 runs sama prompt. Harus variatif.
    // ============================================================
    printf("\n[Demo 2] Variation (1-token prompt, 5 runs SAME prompt):\n");
    if (dataset_size() > 0) {
        // Ambil prompt dari sampel pertama (topik A)
        const Sample& s = ds_get(0);
        int cap = std::max(1, samp_max_new_tokens());
        std::vector<int> pids_d2(s.ids, s.ids + 1);
        printf("  Prompt: '%s'\n", g_tokenizer.decode_sequence(pids_d2).c_str());
        for (int run = 0; run < 5; run++) {
            std::vector<int> gen(cap, 0);
            int n = spok_generate(s.ids, 1, gen.data(), cap);
            std::vector<int> gen_ids(gen.begin(), gen.begin() + n);
            std::string out = g_tokenizer.decode_sequence(gen_ids);
            printf("    [run %d] %s\n", run + 1, out.c_str());
        }
    }

    // ============================================================
    // [VERIFY-TEST] Optional — hanya jika ENABLE_VERIFICATION=true.
    // 3 skenario: (A) prompt dikenal → conf tinggi;
    //             (B) prompt UNK   → conf rendah → rejected;
    //             (C) prompt mixed → conf rendah → rejected.
    // ============================================================
    if (ENABLE_VERIFICATION && dataset_size() > 0) {
        printf("\n[VERIFY-TEST] threshold=%.2f enabled=%d\n",
               CONFIDENCE_THRESHOLD, spok_verify_enabled());

        // A: prompt dari dataset — harus conf tinggi, next != -1
        const Sample& s0 = ds_get(0);
        int nw_a = 0;
        float c_a = spok_predict(s0.ids, 1, &nw_a);
        std::vector<int> known_ids(s0.ids, s0.ids + 1);
        std::string known_str = g_tokenizer.decode_sequence(known_ids);
        std::string next_a_str = "<rejected>";
        if (nw_a != -1) {
            std::vector<int> next_ids = {nw_a};
            next_a_str = g_tokenizer.decode_sequence(next_ids);
        }
        printf("  [A] known '%s' → conf=%.4f next=%s\n",
               known_str.c_str(), c_a, next_a_str.c_str());

        // B: prompt UNK (id=1) — harus conf rendah / rejected
        int unk_ids[1] = {1};
        int nw_b = 0;
        float c_b = spok_predict(unk_ids, 1, &nw_b);
        printf("  [B] unknown <unk> → conf=%.4f next=%s\n",
               c_b, (nw_b == -1) ? "<rejected>" : g_tokenizer.decode(nw_b).c_str());

        // C: prompt mixed (UNK di tengah) — harus conf rendah / rejected
        int mixed_ids[3] = { s0.ids[0], 1, s0.ids[0] };
        int nw_c = 0;
        float c_c = spok_predict(mixed_ids, 3, &nw_c);
        printf("  [C] mixed (UNK inserted) → conf=%.4f next=%s\n",
               c_c, (nw_c == -1) ? "<rejected>" : g_tokenizer.decode(nw_c).c_str());

        // Interpretasi
        if (nw_b == -1 || nw_c == -1) {
            printf("  [VERIFY-TEST] \u2713 threshold bekerja (ada yang rejected)\n");
        } else {
            printf("  [VERIFY-TEST] \u26a0 tidak ada yang rejected (model terlalu yakin/UNK jarang)\n");
        }
    }

    return 0;
}
#endif