// =============================================================================
//  §C SETUP & MIRROR DATASET (flag jendela EKSAK + dedup seperti host)
// =============================================================================
static std::vector<char>   g_winflag;    // paralel dengan g_dataset
static std::vector<Sample> g_evalset;    // hold-out (tidak dilatih)
static std::vector<char>   g_evalflag;

// Mirror PERSIS push_full_sequence_sample() host + pencatatan flag jendela.
// sink_size literal 2 agar identik host; window_size = MAXLEN sehingga otomatis
// ikut berubah bila MAXLEN dinaikkan (mis. 12 -> 16). Konsistensi dengan
// MODERN_SINK_TOKENS diuji di L0.3.
static void mirror_push(const std::vector<int>& wid,
                        std::vector<Sample>& dst, std::vector<char>& flags) {
    int len = (int)wid.size();
    if (len < 2) return;
    int eos = eos_id();

    if (len <= MAXLEN) {
        Sample sm;
        for (int i = 0; i < MAXLEN; i++) { sm.ids[i] = 0; sm.targets[i] = 0; sm.labels[i] = 0; }
        for (int i = 0; i < len; i++) {
            sm.ids[i]     = wid[i];
            sm.targets[i] = (i + 1 < len) ? wid[i + 1] : eos;
            sm.labels[i]  = (i + 1 < len) ? std::min(i + 2, NCLASSES - 1) : 0;
        }
        sm.prefix_len = len;
        sm.next_word  = sm.targets[len - 1];
        dst.push_back(sm); flags.push_back(0);
        return;
    }
    int sink_size = 2, window_size = MAXLEN;
    for (int start = sink_size; start + (window_size - sink_size) <= len; start++) {
        Sample sm;
        for (int i = 0; i < MAXLEN; i++) { sm.ids[i] = 0; sm.targets[i] = 0; sm.labels[i] = 0; }
        sm.ids[0] = wid[0]; sm.targets[0] = wid[1];     sm.labels[0] = 1;
        sm.ids[1] = wid[1]; sm.targets[1] = wid[start]; sm.labels[1] = 2;
        for (int i = 0; i < window_size - sink_size; i++) {
            int real = start + i;
            sm.ids[sink_size + i]     = wid[real];
            sm.targets[sink_size + i] = (real + 1 < len) ? wid[real + 1] : eos;
            sm.labels[sink_size + i]  = (real + 1 < len) ? std::min(sink_size + i + 2, NCLASSES - 1) : 0;
        }
        sm.prefix_len = window_size;
        sm.next_word  = sm.targets[window_size - 1];
        dst.push_back(sm); flags.push_back(1);
    }
}

static void mirror_build(const std::vector<std::vector<std::string> >& sents,
                         std::vector<Sample>& dst, std::vector<char>& flags) {
    dst.clear(); flags.clear();
    for (size_t s = 0; s < sents.size(); s++) {
        std::vector<int> wid; bool ok = true;
        for (size_t k = 0; k < sents[s].size(); k++) {
            int id = g_tokenizer.encode(sents[s][k]);
            if (id == 1 && sents[s][k] != UNK_TOKEN) { ok = false; break; }
            wid.push_back(id);
        }
        if (!ok || wid.empty()) continue;
        mirror_push(wid, dst, flags);
    }
}

// Mirror aturan append_sentences(): min/max kata + dedup berbasis key kalimat.
static void dedup_like_host(std::vector<std::vector<std::string> >& s) {
    std::vector<std::vector<std::string> > out;
    std::unordered_set<std::string> seen;
    for (size_t i = 0; i < s.size(); i++) {
        std::vector<std::string> w = s[i];
        if ((int)w.size() < DATASET_MIN_WORDS) continue;
        if ((int)w.size() > DATASET_MAX_WORDS) w.resize(DATASET_MAX_WORDS);
        std::string key;
        for (size_t k = 0; k < w.size(); k++) { key += w[k]; key += ' '; }
        if (seen.count(key)) continue;
        seen.insert(key);
        out.push_back(w);
    }
    s.swap(out);
}

static void rebuild_flags() {
    std::vector<Sample> tmp; std::vector<char> fl;
    mirror_build(g_sentences, tmp, fl);
    if (fl.size() == g_dataset.size()) {
        g_winflag = fl;
    } else {
        // fallback aman (tidak boleh terjadi bila mirror benar)
        g_winflag.assign(g_dataset.size(), 0);
        for (size_t i = 0; i < g_dataset.size(); i++)
            g_winflag[i] = (g_dataset[i].prefix_len == MAXLEN) ? 1 : 0;
    }
}

static void setup_fallback() {
    g_sentences.clear();
    g_folder_mode = false;
    g_tokenizer.build_from_corpus();
    build_dataset_fallback();
    g_winflag.assign(g_dataset.size(), 0);
    g_evalset.clear(); g_evalflag.clear();
}

static void setup_folder_like_host() {
    std::vector<std::vector<std::string> > s = read_dataset_folder();
    if (!s.empty()) {
        g_sentences = s; g_folder_mode = true;
        g_tokenizer.build_from_sentences(s);
        build_dataset_from_sentences(s);
        rebuild_flags();
        g_evalset.clear(); g_evalflag.clear();
    } else {
        setup_fallback();
    }
}

static void setup_sentences(const std::vector<std::vector<std::string> >& in) {
    std::vector<std::vector<std::string> > s = in;
    dedup_like_host(s);
    g_sentences = s; g_folder_mode = true;
    g_tokenizer.build_from_sentences(s);
    build_dataset_from_sentences(s);
    rebuild_flags();
    g_evalset.clear(); g_evalflag.clear();
}

// Hold-out nyata: vocab dibangun dari SEMUA kalimat, training hanya dari subset.
static void setup_split(const std::vector<std::vector<std::string> >& in, double train_frac) {
    std::vector<std::vector<std::string> > s = in;
    dedup_like_host(s);
    if (s.size() < 2) { setup_sentences(s); return; }
    size_t ntr = (size_t)((double)s.size() * train_frac);
    if (ntr < 1) ntr = 1;
    if (ntr >= s.size()) ntr = s.size() - 1;
    std::vector<std::vector<std::string> > tr(s.begin(), s.begin() + ntr);
    std::vector<std::vector<std::string> > te(s.begin() + ntr, s.end());
    g_tokenizer.build_from_sentences(s);
    g_sentences = tr; g_folder_mode = true;
    build_dataset_from_sentences(tr);
    rebuild_flags();
    mirror_build(te, g_evalset, g_evalflag);
}

static void reinit_model(int seed = SEED) {
    std::mt19937 rng(seed);
    g_model.init((int)g_tokenizer.id2word.size(), DIM, N_BLOCKS, GQA_HEADS, FFN_DIM, rng);
    g_scale.d = DIM; g_scale.heads = GQA_HEADS; g_scale.nb = N_BLOCKS; g_scale.fd = FFN_DIM;
    g_snapshot.clear();
}

