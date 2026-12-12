// =============================================================================
//  §F5 — KORPUS BERSTRUKTUR + ORACLE  [STE-3 §7.2 Jebakan A]
// -----------------------------------------------------------------------------
//  Kata acak tidak punya pola → floor log(V) → kurva datar → SALAH menyimpulkan
//  "architecture-limited". Korpus ini punya agreement kelas + dependensi
//  jarak-jauh yang bisa dikendalikan, sehingga sumbu D punya pola nyata.
//
//  Tata bahasa (panjang `words` >= 6):
//    p0        : opener o_m  bila anchor_pos==0, else filler
//    p1        : subjek s_i  (kelas = i % n_class)
//    p2        : verba v_j   dengan j % n_class == kelas subjek  (agreement)
//    p3        : opener o_m  bila anchor_pos==3, else objek b_k
//    p4..w-2   : filler f_*
//    p(w-1)    : closer c_m  (m SAMA dengan opener → dependensi jarak-jauh)
//  anchor_pos==0 → opener terlihat sebagai sink; ==3 → bisa ter-eviksi.
// =============================================================================
struct StructuredCorpus {
    std::vector<std::vector<std::string> > sentences;
    int n_open, n_subj, n_verb, n_obj, n_fill, n_class;
    int words, anchor_pos;
    StructuredCorpus() : n_open(0), n_subj(0), n_verb(0), n_obj(0),
                         n_fill(0), n_class(0), words(0), anchor_pos(0) {}
};

static StructuredCorpus gen_structured(int n_sent, int words, int scale,
                                       int anchor_pos, unsigned seed) {
    StructuredCorpus C;
    C.words = std::max(6, words);
    C.anchor_pos = (anchor_pos == 3) ? 3 : 0;
    C.n_class = std::max(2, std::min(4, scale));
    C.n_open  = std::max(2, 2 * scale);
    C.n_subj  = std::max(4, 4 * scale);
    C.n_verb  = std::max(4, 4 * scale * C.n_class);
    C.n_obj   = std::max(4, 4 * scale);
    C.n_fill  = std::max(4, 6 * scale);
    std::mt19937 rng(seed);
    char buf[32];
    for (int s = 0; s < n_sent; s++) {
        int m = (int)(rng() % (unsigned)C.n_open);
        int i = (int)(rng() % (unsigned)C.n_subj);
        int cls = i % C.n_class;
        int vbase = (int)(rng() % (unsigned)std::max(1, C.n_verb / C.n_class));
        int j = vbase * C.n_class + cls;
        if (j >= C.n_verb) j = cls;
        int k = (int)(rng() % (unsigned)C.n_obj);
        std::vector<std::string> w;
        for (int p = 0; p < C.words; p++) {
            if (p == C.anchor_pos)                 std::snprintf(buf, sizeof(buf), "o%d", m);
            else if (p == 1)                       std::snprintf(buf, sizeof(buf), "s%d", i);
            else if (p == 2)                       std::snprintf(buf, sizeof(buf), "v%d", j);
            else if (p == 3 && C.anchor_pos != 3)  std::snprintf(buf, sizeof(buf), "b%d", k);
            else if (p == C.words - 1)             std::snprintf(buf, sizeof(buf), "c%d", m);
            else std::snprintf(buf, sizeof(buf), "f%d", (int)(rng() % (unsigned)C.n_fill));
            w.push_back(std::string(buf));
        }
        C.sentences.push_back(w);
    }
    return C;
}

// [T20] E analitik dari tata bahasa yang DIKETAHUI, bukan entropi empiris
// k-gram pada korpus berhingga (yang bias rendah). Dihitung per posisi target:
// entropi token berikutnya_given prefix, dirata-rata atas `words` posisi.
static double structured_oracle_entropy(const StructuredCorpus& C) {
    if (C.words < 6 || C.n_open <= 0 || C.n_subj <= 0) return 0.0;
    double lg_open = std::log((double)C.n_open);
    double lg_subj = std::log((double)C.n_subj);
    double lg_verb = std::log((double)std::max(1, C.n_verb / std::max(1, C.n_class)));
    double lg_obj  = std::log((double)C.n_obj);
    double lg_fill = std::log((double)C.n_fill);
    double sum = 0.0;
    for (int t = 0; t < C.words; t++) {
        int nxt = t + 1;
        if (nxt >= C.words) { sum += 0.0; continue; }        // target EOS: deterministik
        if (nxt == C.words - 1) { sum += 0.0; continue; }    // closer: deterministik dari opener
        if (nxt == C.anchor_pos)      sum += lg_open;
        else if (nxt == 1)            sum += lg_subj;
        else if (nxt == 2)            sum += lg_verb;
        else if (nxt == 3)            sum += (C.anchor_pos == 3) ? 0.0 : lg_obj;
        else                          sum += lg_fill;
    }
    return sum / (double)C.words;
}

// Oracle: entropi empiris prediktor k-gram terbaik pada korpus yang SAMA.
// Ini batas referensi yang DIKETAHUI, bukan parameter bebas fit.
// BATAS JUJUR: pada korpus berhingga ia bias rendah; k dan jumlah konteks
// wajib dilaporkan agar pembaca tahu kekuatan referensi ini.
struct OracleInfo { double entropy; int k; long contexts, tokens; };

static OracleInfo oracle_entropy_k(const std::vector<Sample>& ds, int k) {
    OracleInfo O; O.entropy = 0; O.k = std::max(1, k); O.contexts = 0; O.tokens = 0;
    std::unordered_map<std::string, std::unordered_map<int, long> > tab;
    std::unordered_map<std::string, long> tot;
    for (size_t i = 0; i < ds.size(); i++) {
        const Sample& s = ds[i];
        for (int t = 0; t < s.prefix_len; t++) {
            int lo = std::max(0, t - O.k + 1);
            std::string key;
            for (int q = lo; q <= t; q++) { key += std::to_string((long long)s.ids[q]); key += ','; }
            tab[key][s.targets[t]]++; tot[key]++; O.tokens++;
        }
    }
    O.contexts = (long)tab.size();
    if (O.tokens <= 0) return O;
    double acc = 0;
    for (std::unordered_map<std::string, long>::iterator it = tot.begin(); it != tot.end(); ++it) {
        long n = it->second;
        std::unordered_map<int, long>& row = tab[it->first];
        double H = 0;
        for (std::unordered_map<int, long>::iterator jt = row.begin(); jt != row.end(); ++jt) {
            double p = (double)jt->second / (double)n;
            if (p > 0) H -= p * std::log(p);
        }
        acc += (double)n * H;
    }
    O.entropy = acc / (double)O.tokens;
    return O;
}

