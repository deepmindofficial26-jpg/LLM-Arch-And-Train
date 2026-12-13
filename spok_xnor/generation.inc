// =========================================================
// [MSP2-4] spok_generate dengan top-p sampling opsional
// =========================================================
EXPORT int spok_generate(const int* prompt_ids, int prompt_len, int* out_ids, int max_new_tokens) {
    if (!prompt_ids || prompt_len <= 0 || !out_ids || max_new_tokens <= 0) return 0;
    if (g_model.vocab_size <= 0 || g_tokenizer.id2word.empty()) return 0;
    int V = g_model.vocab_size, eos = eos_id();
    if (eos < 0 || eos >= V) eos = 0;
    int limit = std::min(max_new_tokens, samp_max_new_tokens());
    if (limit <= 0) limit = 1;
    std::vector<int> ctx;
    int start = std::max(0, prompt_len - MAXLEN);
    for (int i = start; i < prompt_len; i++) {
        int id = prompt_ids[i];
        if (id >= 0 && id < V) ctx.push_back(id);
    }
    if (ctx.empty()) return 0;
    std::unordered_set<int> seen(ctx.begin(), ctx.end());
    int produced = 0;
    for (int step = 0; step < limit; step++) {
        std::vector<float> logits((size_t)ctx.size() * V);
        std::vector<float> role_logits((size_t)ctx.size() * NCLASSES);
        std::vector<std::vector<float>> aaw;
        g_model.forward(ctx.data(), (int)ctx.size(), logits.data(), aaw, role_logits.data());
        g_last_aw = aaw;
        g_last_roles.assign((int)ctx.size(), 0);
        for (int t = 0; t < (int)ctx.size(); t++) {
            const float* rr = &role_logits[(size_t)t * NCLASSES];
            int bc = 0; float bv = rr[0];
            for (int c = 1; c < NCLASSES; c++) if (rr[c] > bv) { bv = rr[c]; bc = c; }
            g_last_roles[t] = bc;
        }

        // titik pertama
                const float* row = &logits[(size_t)(ctx.size() - 1) * V];

        // --- Ambil parameter sampling dari config runtime ---
        const float rep_pen  = samp_rep_penalty();
        const float temp     = std::max(samp_temperature(), 1e-3f);
        const int   top_k    = samp_top_k();
        const float top_p    = samp_top_p();
        const int   min_new  = samp_min_new_tokens();
        const float min_conf = samp_min_confidence();

        std::vector<float> sc(V);
        for (int v = 0; v < V; v++) {
            float s = row[v];
            if (v != eos && seen.count(v))
                s = (s > 0.0f) ? s / rep_pen : s * rep_pen;
            sc[v] = s;
        }
        sc[0] = -1e9f;
        if (V > 1) sc[1] = -1e9f;
        if (produced < min_new && eos >= 0 && eos < V) sc[eos] = -1e9f;
        for (auto& s : sc) s /= temp;

        // Top-K dari config
        if (top_k > 0 && top_k < V) {
            std::vector<int> order(V);
            for (int v = 0; v < V; v++) order[v] = v;
            std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                              [&](int a, int b) { return sc[a] > sc[b]; });
            float thr = sc[order[top_k - 1]];
            for (int v = 0; v < V; v++) if (sc[v] < thr) sc[v] = -1e9f;
        }

        // Nucleus (top-p) sampling — hanya jika sample_mode aktif
        int best = 0; float conf = 0.0f;
        if (samp_sample_mode() != 0) {
            float mx = -1e9f;
            for (int v = 0; v < V; v++) mx = std::max(mx, sc[v]);
            float sum = 0; std::vector<float> probs(V);
            for (int v = 0; v < V; v++) { probs[v] = std::exp(sc[v] - mx); sum += probs[v]; }
            if (sum > 0 && std::isfinite(sum)) {
                for (int v = 0; v < V; v++) probs[v] /= sum;
                if (top_p > 0.0f && top_p < 1.0f) {
                    std::vector<int> order(V);
                    for (int v = 0; v < V; v++) order[v] = v;
                    std::sort(order.begin(), order.end(),
                              [&](int a, int b) { return probs[a] > probs[b]; });
                    float cum = 0; int keep = V;
                    for (int i = 0; i < V; i++) {
                        cum += probs[order[i]];
                        if (cum >= top_p) { keep = i + 1; break; }
                    }
                    if (keep <= 0) keep = 1;
                    std::vector<bool> mask(V, false);
                    for (int i = 0; i < keep; i++) mask[order[i]] = true;
                    float new_sum = 0;
                    for (int v = 0; v < V; v++) {
                        if (!mask[v]) probs[v] = 0.0f; else new_sum += probs[v];
                    }
                    if (new_sum > 0)
                        for (int v = 0; v < V; v++) probs[v] /= new_sum;
                }
                // [FIX] Non-deterministic seed: per-call counter + wall-clock
                // entropy + context hash + step. Ensures varied output across
                // calls (same run) and across runs (different process).
                static uint32_t s_gen_call_counter = 0;
                uint32_t call_id = s_gen_call_counter++;
                uint32_t entropy = (uint32_t)std::chrono::steady_clock::now()
                                       .time_since_epoch().count();
                uint32_t seed = 0x1234ABCDu;
                for (int id : ctx) seed = seed * 31u + (uint32_t)id;
                seed ^= (uint32_t)(step * 7777);
                seed ^= call_id * 2654435761u;   // Knuth multiplicative
                seed ^= entropy;
                std::mt19937 sampler(seed);
                std::uniform_real_distribution<float> uni(0.0f, 1.0f);
                float r = uni(sampler);
                float cum = 0; best = 0;
                for (int v = 0; v < V; v++) { cum += probs[v]; if (r <= cum) { best = v; break; } }
                conf = probs[best];
            } else {
                float mx2 = -1e9f;
                for (int v = 0; v < V; v++) if (sc[v] > mx2) { mx2 = sc[v]; best = v; }
                conf = 0.0f;
            }
        } else {
            // Greedy (legacy MSP1, dipakai bila sample_mode=0)
            float mx = -1e9f;
            for (int v = 0; v < V; v++) if (sc[v] > mx) { mx = sc[v]; best = v; }
            float sum = 0;
            for (int v = 0; v < V; v++) sum += std::exp(sc[v] - mx);
            conf = (sum > 0 && std::isfinite(sum)) ? std::exp(sc[best] - mx) / sum : 0.0f;
        }

        if (best == eos) break;
        if (produced >= min_new && conf < min_conf) break;
        out_ids[produced++] = best;
        ctx.push_back(best);
        seen.insert(best);
        if ((int)ctx.size() > MAXLEN) {
            ctx.erase(ctx.begin() + 2);
        }
        // titik kedua 
    }
    return produced;
}

EXPORT int spok_generate_text(const char* prompt, char* out_buf, int out_cap) {
    if (!prompt || !out_buf || out_cap <= 0) return 0;
    out_buf[0] = '\0';
    std::vector<int> ids = g_tokenizer.tokenize(prompt);
    if (ids.empty()) return 0;
    int cap = std::max(1, samp_max_new_tokens());
    std::vector<int> gen(cap, 0);
    int n = spok_generate(ids.data(), (int)ids.size(), gen.data(), cap);
    // [BPE-UPGRADE] decode seluruh sequence, bukan per-token (karena token
    // multi-byte dan perlu UTF-8 aware)
    std::vector<int> out_ids(gen.begin(), gen.begin() + n);
    g_decode_buf = g_tokenizer.decode_sequence(out_ids);
    int cpy = std::min(out_cap - 1, (int)g_decode_buf.size());
    memcpy(out_buf, g_decode_buf.data(), cpy);
    out_buf[cpy] = '\0';
    return n;
}

// [LEGACY] Signature lama — dipertahankan untuk backward compat.
// Mengembalikan attention weights (bukan hidden activations) dari g_last_aw[layer_idx].
// Cap 4096 float untuk safety (caller yang butuh lebih pakai _ex).
// Catatan: "HIDDEN" dihapus dari config; LEGACY_CAP hardcoded.
EXPORT void spok_get_layer_activations(int layer_idx, float* out) {
    if (layer_idx < 0 || layer_idx >= N_BLOCKS || g_last_aw.empty() || !out) return;
    const int LEGACY_CAP = 4096;
    const auto& a = g_last_aw[layer_idx];
    int sz = std::min((int)a.size(), LEGACY_CAP);
    for (int i = 0; i < sz; i++) out[i] = a[i];
}

// [NEW] Versi eksplisit — caller tentukan max_out, return actual count.
// Pakai ini kalau butuh kontrol penuh ukuran buffer.
EXPORT int spok_get_layer_activations_ex(int layer_idx, float* out, int max_out) {
    if (layer_idx < 0 || layer_idx >= N_BLOCKS || g_last_aw.empty() ||
        !out || max_out <= 0) return 0;
    const auto& a = g_last_aw[layer_idx];
    int sz = std::min((int)a.size(), max_out);
    for (int i = 0; i < sz; i++) out[i] = a[i];
    return sz;
}

EXPORT float spok_evaluate() { int c, w; return eval_all(c, w); }

// [MSP2-6] Perplexity murni
EXPORT float spok_perplexity() {
    float ce = compute_epoch_ce_pure();
    if (!std::isfinite(ce)) return 0.0f;
    if (ce > 50.0f) ce = 50.0f;  // clamp untuk cegah exp overflow
    return std::exp(ce);
}

// [MSP2-7] Selftest per lapisan
EXPORT int spok_layer_selftest(int verbose) {
    int failures = 0;
    // [CKPT] Also check Ctrl+C between layer tests
    std::mt19937 rng(42);
    if (g_ctrl_c_pressed) return failures;  // skip remaining tests
    // --- RMSNorm ---
    {
        RMSNorm n; n.init(16);
        std::vector<float> in(16, 0.5f), out(16);
        n.forward(in.data(), out.data());
        bool ok = true;
        for (float v : out) if (!std::isfinite(v)) ok = false;
        std::vector<float> go(16, 1.0f), gi(16);
        n.backward(in.data(), go.data(), gi.data(), 0.001f);
        for (float v : gi) if (!std::isfinite(v)) ok = false;
        if (!ok) failures++;
        if (verbose) printf("[selftest] RMSNorm: %s\n", ok ? "OK" : "FAIL");
    }
    // --- Linear ---
    {
        Linear l; l.init(16, 32, rng);
        std::vector<float> in(16, 0.1f), out(32);
        l.forward(in.data(), out.data());
        bool ok = true;
        for (float v : out) if (!std::isfinite(v)) ok = false;
        std::vector<float> go(32, 1.0f), gi(16);
        l.backward(in.data(), go.data(), gi.data(), 0.001f);
        for (float v : gi) if (!std::isfinite(v)) ok = false;
        if (!ok) failures++;
        if (verbose) printf("[selftest] Linear: %s\n", ok ? "OK" : "FAIL");
    }
    // --- MHA ---
    {
        MultiHeadAttention a; a.init(16, 2, rng);
        std::vector<float> in((size_t)4 * 16, 0.1f), out((size_t)4 * 16);
        std::vector<float> aw;
        a.forward(in.data(), 4, out.data(), aw);
        bool ok = true;
        for (float v : out) if (!std::isfinite(v)) ok = false;
        for (float v : aw) if (!std::isfinite(v)) ok = false;
        std::vector<float> go((size_t)4 * 16, 0.1f), gi((size_t)4 * 16);
        a.backward(in.data(), aw, go.data(), 4, gi.data(), 0.001f);
        for (float v : gi) if (!std::isfinite(v)) ok = false;
        if (!ok) failures++;
        if (verbose) printf("[selftest] MHA: %s\n", ok ? "OK" : "FAIL");
    }
    // --- FeedForward ---
    {
        FeedForward f; f.init(16, 32, rng);
        std::vector<float> in(16, 0.1f), out(16), hid(32);
        f.forward(in.data(), out.data(), hid);
        bool ok = true;
        for (float v : out) if (!std::isfinite(v)) ok = false;
        std::vector<float> go(16, 1.0f), gi(16);
        f.backward(in.data(), hid, go.data(), gi.data(), 0.001f);
        for (float v : gi) if (!std::isfinite(v)) ok = false;
        if (!ok) failures++;
        if (verbose) printf("[selftest] FeedForward: %s\n", ok ? "OK" : "FAIL");
    }
    // --- TransformerBlock ---
    {
        TransformerBlock b; b.init(16, 2, 32, rng);
        std::vector<float> in((size_t)4 * 16, 0.1f), out((size_t)4 * 16);
        std::vector<float> aw;
        b.forward(in.data(), 4, out.data(), aw);
        bool ok = true;
        for (float v : out) if (!std::isfinite(v)) ok = false;
        std::vector<float> go((size_t)4 * 16, 0.1f), gi((size_t)4 * 16);
        b.backward(in.data(), 4, go.data(), aw, gi.data(), 0.001f);
        for (float v : gi) if (!std::isfinite(v)) ok = false;
        if (!ok) failures++;
        if (verbose) printf("[selftest] TransformerBlock: %s\n", ok ? "OK" : "FAIL");
    }
    return failures;
}

EXPORT int spok_export_bin(const char* path) {
    if (!g_model.params_healthy()) return -6;
    if (!path) return -1;
    FILE* f = fopen(path, "wb"); if (!f) return -1;
    bool ok = write_core(f);
    if (fclose(f) != 0) ok = false;
    return ok ? 0 : -7;
}

EXPORT int spok_import_bin(const char* path) {
    if (!path) return -1;
    FILE* f = fopen(path, "rb"); if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0 || sz > (long)(1LL * 1024 * 1024 * 1024)) { fclose(f); return -5; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    std::vector<uint8_t> buf(sz);
    if (fread(buf.data(), 1, sz, f) != (size_t)sz) { fclose(f); return -5; }
    fclose(f);
    return load_core(buf.data(), buf.size()) ? 0 : -5;
}

EXPORT int spok_load_weights_from_memory(const uint8_t* data, int len) {
    if (!data || len <= 0) return -1;
    return load_core(data, (size_t)len) ? 0 : -5;
}

EXPORT int spok_load_vocab_from_memory(const char* json, int len) {
    if (!json || len <= 0) return -1;
    std::string text(json, (size_t)len);
    if (!g_tokenizer.load_memory(text)) return -5;
    std::mt19937 rng(42);
    g_model.init((int)g_tokenizer.id2bytes.size(), DIM, N_BLOCKS, GQA_HEADS, FFN_DIM, rng);
    return 0;
}

EXPORT int spok_load_dataset_from_memory(const char* data, int len) {
    if (!data || len <= 0 || g_tokenizer.id2word.empty()) return -1;
    std::string text(data, (size_t)len);
    std::vector<std::vector<std::string>> sentences;
    std::unordered_set<std::string> seen;
    append_sentences(sentences, text, seen);
    if (sentences.empty()) return -2;
    g_sentences = sentences;
    g_folder_mode = true;
    build_dataset_from_sentences(g_sentences);
    return dataset_size();
}

