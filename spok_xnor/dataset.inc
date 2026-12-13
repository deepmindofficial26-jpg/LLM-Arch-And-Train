// =========================================================
// DATASET DINAMIS (guarded)
// =========================================================
static std::vector<Sample> g_dataset;
static std::vector<std::vector<std::string>> g_sentences;
static bool g_folder_mode = false;

static constexpr int DATASET_HARD_SAMPLE_LIMIT = 2000000; // [1M-UPGRADE] was 500K
static int dataset_size() { return (int)g_dataset.size(); }
static const Sample& ds_get(int i) { return g_dataset[i]; }
static int eos_id() { return g_tokenizer.encode(EOS_TOKEN); }

static std::string clean_word(const std::string& raw) {
    size_t a = 0, b = raw.size();
    while (a < b && !std::isalnum((unsigned char)raw[a])) a++;
    while (b > a && !std::isalnum((unsigned char)raw[b - 1])) b--;
    std::string w = raw.substr(a, b - a);
    for (auto& c : w) c = std::tolower((unsigned char)c);
    return w;
}

static void append_sentences(std::vector<std::vector<std::string>>& out,
                             const std::string& text,
                             std::unordered_set<std::string>& seen) {
    std::istringstream f(text);
    std::string line;
    int line_count = 0;
    while (std::getline(f, line)) {
        // [SIGINT] cek setiap 4096 baris — responsif ≤0.1 detik
        if ((line_count++ & 4095) == 0 && g_ctrl_c_pressed) return;
        if ((int)out.size() >= DATASET_HARD_SAMPLE_LIMIT) break; // guard OOM
        std::istringstream iss(line);
        std::string raw;
        std::vector<std::string> words;
        while (iss >> raw) {
            std::string w = clean_word(raw);
            if (!w.empty()) words.push_back(w);
        }
        if ((int)words.size() < DATASET_MIN_WORDS) continue;
        if ((int)words.size() > DATASET_MAX_WORDS) words.resize(DATASET_MAX_WORDS);
        std::string key;
        for (const auto& w : words) { key += w; key += ' '; }
        if (seen.count(key)) continue;
        seen.insert(key);
        out.push_back(words);
    }
}

static std::vector<std::vector<std::string>> read_dataset_folder() {
    std::vector<std::vector<std::string>> out;
    if (DATASET_DIR == nullptr || DATASET_DIR[0] == '\0') return out;
    DIR* d = opendir(DATASET_DIR);
    if (!d) return out;
    std::vector<std::string> files;
    struct dirent* ent;
    while ((ent = readdir(d)) != nullptr) {
        std::string name = ent->d_name;
        if (name.size() > 4 && name[0] != '.' &&
            name.compare(name.size() - 4, 4, ".txt") == 0)
            files.push_back(name);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    std::unordered_set<std::string> seen;
    int file_idx = 0;
    for (const auto& name : files) {
        if (g_ctrl_c_pressed) {
            printf("[DATA] Ctrl+C — menghentikan read_dataset_folder pada file %d/%zu\n",
                   file_idx, files.size());
            break;
        }
        file_idx++;
        printf("[DATA] reading %d/%d: %s\n", file_idx, (int)files.size(), name.c_str());
        std::string path = std::string(DATASET_DIR) + "/" + name;
        std::ifstream f(path);
        if (!f.is_open()) continue;
        std::stringstream ss; ss << f.rdbuf();
        size_t before = out.size();
        append_sentences(out, ss.str(), seen);
        printf("[DATA]   +%zu kalimat (total %zu)\n", out.size() - before, out.size());
        if ((int)out.size() >= DATASET_HARD_SAMPLE_LIMIT) break;
    }
    return out;
}

static void push_full_sequence_sample(const std::vector<int>& wid) {
    int len = (int)wid.size();
    if (len < 2) return;
    if (dataset_size() >= DATASET_HARD_SAMPLE_LIMIT) return; // guard OOM
    int eos = eos_id();
    if (eos < 0) eos = 0;                                    // guard

    if (len <= MAXLEN) {
        Sample sm;
        for (int i = 0; i < MAXLEN; i++) { sm.ids[i] = 0; sm.targets[i] = 0; sm.labels[i] = 0; }
        for (int i = 0; i < len; i++) {
            sm.ids[i] = wid[i];
            sm.targets[i] = (i + 1 < len) ? wid[i + 1] : eos;
            sm.labels[i]  = (i + 1 < len) ? std::min(i + 2, NCLASSES - 1) : 0;
        }
        sm.prefix_len = len;
        sm.next_word = sm.targets[len - 1];
        g_dataset.push_back(sm);
        return;
    }

    // [FIX] Sink size dari config. Sebelumnya hardcode 2, padahal attention_kit
    // dan kv_cache pakai MODERN_SINK_TOKENS → latent inconsistency kalau config diubah.
    int sink_size = MODERN_SINK_TOKENS;
    int window_size = MAXLEN;
    if (sink_size < 0 || window_size <= sink_size || window_size > MAXLEN) {
        SPOK_GUARD_MSG("dataset", "MAXLEN tidak konsisten vs MODERN_SINK_TOKENS — sample di-skip");
        return;
    }
    int stride = window_size - sink_size;   // [PERF] stride=window, bukan 1
    for (int start = sink_size; start + (window_size - sink_size) <= len; start += stride) {
        if (dataset_size() >= DATASET_HARD_SAMPLE_LIMIT) break;
        Sample sm;
        for (int i = 0; i < MAXLEN; i++) { sm.ids[i] = 0; sm.targets[i] = 0; sm.labels[i] = 0; }
        // Sink tokens (generalisasi; IDENTIK dengan kode lama saat MODERN_SINK_TOKENS=2)
        for (int s = 0; s < sink_size; s++) {
            sm.ids[s] = wid[s];
            sm.targets[s] = (s + 1 < len) ? wid[s + 1] : eos;
            sm.labels[s] = std::min(s + 1, NCLASSES - 1);
        }
        // Sliding window tokens
        for (int i = 0; i < window_size - sink_size; i++) {
            int real_idx = start + i;
            sm.ids[sink_size + i] = wid[real_idx];
            sm.targets[sink_size + i] = (real_idx + 1 < len) ? wid[real_idx + 1] : eos;
            sm.labels[sink_size + i] = (real_idx + 1 < len) ? std::min(sink_size + i + 2, NCLASSES - 1) : 0;
        }
        sm.prefix_len = window_size;
        sm.next_word = sm.targets[window_size - 1];
        g_dataset.push_back(sm);
    }
}

static void build_dataset_from_sentences(const std::vector<std::vector<std::string>>& sentences) {
    g_dataset.clear();
    int nv = (int)g_tokenizer.id2word.size();
    int truncated = 0;
    size_t total = sentences.size();
    for (size_t idx = 0; idx < total; idx++) {
        if (dataset_size() >= DATASET_HARD_SAMPLE_LIMIT) break;
        // [SIGINT] cek setiap 1024 kalimat, log progress setiap 50K
        if ((idx & 1023) == 0) {
            if (g_ctrl_c_pressed) {
                printf("[DATA] Ctrl+C — stop build dataset pada %zu/%zu\n", idx, total);
                break;
            }
            if (idx > 0 && (idx % 50000) == 0) {
                printf("[DATA] build: %zu/%zu (%.1f%%) — %d samples\n",
                       idx, total, 100.0 * idx / total, dataset_size());
            }
        }
        const auto& s = sentences[idx];
        std::string line;
        for (const auto& w : s) { if (!line.empty()) line += ' '; line += w; }
        std::vector<int> wid = g_tokenizer.tokenize(line);
        if (wid.empty()) continue;
        bool ok = true;
        for (int id : wid) if (id < 0 || id >= nv) { ok = false; break; }
        if (!ok) continue;
        if ((int)wid.size() > MAXLEN * 4) {
            wid.resize(MAXLEN * 4);
            truncated++;
        }
        push_full_sequence_sample(wid);
    }
    if (truncated > 0)
        printf("[DATA] Truncated %d sequences (>MAXLEN*4 tokens)\n", truncated);
    printf("[DATA] build DONE: %d samples from %zu sentences\n",
           dataset_size(), total);
}

static void build_dataset_fallback() {
    g_dataset.clear();
    for (int si = 0; si < CORPUS_SIZE; si++) {
        const Sentence& sent = CORPUS[si];
        std::vector<int> wid = { sent.s, sent.p, sent.o, sent.k };
        push_full_sequence_sample(wid);
    }
}
