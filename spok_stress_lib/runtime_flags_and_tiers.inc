// =============================================================================
//  §B1 — FLAG RUNTIME & TIER  [Poin 1, 2, 5]
// -----------------------------------------------------------------------------
//  g_no_limit   : true -> out_of_time() SELALU false. Dipaksa oleh ForceScope
//                 untuk tier WAJIB & TERJAMIN agar uji inti tidak terpotong.
//  g_eval_every : evaluasi tiap N epoch. 1 = paritas host, 5 = hemat ~35% waktu.
//                 TIDAK mengubah gradien sedikit pun, hanya frekuensi ukur.
//  g_train_cap  : cap evaluasi khusus di dalam train_mirror (0 = g_eval_cap).
// =============================================================================
static bool g_no_limit   = false;
// [STE-3 G12] Deadline ABSOLUT (detik sejak g_t0) untuk satu panggilan
// train_mirror. 0 = tanpa batas → uji selesai. Planner (C) yang mengisi ini
// per envelope seksi; budget global TIDAK lagi memotong epoch di tengah.
static double g_train_deadline = 0.0;
static int  g_eval_every = 1;
static int  g_train_cap  = 0;

enum StressTier { TIER_MANDATORY = 0, TIER_GUARANTEED = 1, TIER_OPTIONAL = 2 };

struct ForceScope {
    bool old;
    ForceScope() : old(g_no_limit) { g_no_limit = true; }
    ~ForceScope() { g_no_limit = old; }
};

// Penghitung alokasi bersarang-aman (depth counter).
struct AllocScope {
    unsigned long long c0, b0;
    AllocScope() {
        if (g_alloc_depth++ == 0) { g_alloc_calls = 0ULL; g_alloc_bytes = 0ULL; g_alloc_nb = 0; }
        g_alloc_on = true;
        c0 = g_alloc_calls; b0 = g_alloc_bytes;
    }
    ~AllocScope() {
        if (--g_alloc_depth <= 0) { g_alloc_depth = 0; g_alloc_on = false; }
    }
    unsigned long long calls() const { return g_alloc_calls - c0; }
    unsigned long long bytes() const { return g_alloc_bytes - b0; }
};

struct PerfAcc {
    double fwd_ms, bwd_ms, eval_ms, probe_ms, train_ms;
    unsigned long long fwd_calls, bwd_calls, train_calls;
    unsigned long long fwd_tokens, bwd_tokens, train_tokens;
    unsigned long long alloc_calls, alloc_bytes;
    PerfAcc() { reset(); }
    void reset() {
        fwd_ms = bwd_ms = eval_ms = probe_ms = train_ms = 0.0;
        fwd_calls = bwd_calls = train_calls = 0ULL;
        fwd_tokens = bwd_tokens = train_tokens = 0ULL;
        alloc_calls = alloc_bytes = 0ULL;
    }
};
static PerfAcc g_perf;
// [T12] Diisi planner (C) SEBELUM write_json. -1 = belum diisi.
static int g_cov_planned = -1, g_cov_executed = -1, g_cov_skipped = -1;

// Konfigurasi skala aktif (diisi reinit_scaled; default = config).
struct ScaleCfg { int d, heads, nb, fd; };
static ScaleCfg g_scale = { DIM, GQA_HEADS, N_BLOCKS, FFN_DIM };

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void stress_runtime_reset() {
    g_perf.reset();
    g_alloc_calls = 0ULL; g_alloc_bytes = 0ULL;
    g_alloc_depth = 0; g_alloc_on = false;
    g_probe_parity_maxdiff = 0.0;
}

static double elapsed() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t0).count();
}
static double time_left() { return g_budget - elapsed(); }
// [Poin 1] Budget TIDAK lagi memotong uji inti. ForceScope memasang g_no_limit
// untuk tier WAJIB (L0/L1/P/X/S) dan TERJAMIN (L4 nominal+impossible, L5 A/B).
static bool   out_of_time(double need) {
    if (g_no_limit) return false;
    return time_left() < need + RESERVE_SECONDS;
}
static bool tier_allow(StressTier t) {
    if (t != TIER_OPTIONAL) return true;
    return !out_of_time(120.0);
}
static int train_eval_cap() { return g_train_cap > 0 ? g_train_cap : g_eval_cap; }
static void ensure_dir(const std::string& p) {
#ifdef _WIN32
    _mkdir(p.c_str());
#else
    mkdir(p.c_str(), 0755);
#endif
}
static std::string sp(const std::string& n) { return g_outdir + "/" + n; }

static std::string jesc(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if ((unsigned char)c < 32) o += ' ';
        else o += c;
    }
    return o;
}

static double l2(const std::vector<float>& v) {
    double s = 0; for (size_t i = 0; i < v.size(); i++) s += (double)v[i] * v[i];
    return std::sqrt(s);
}
static double l2p(const float* p, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += (double)p[i] * p[i];
    return std::sqrt(s);
}
static double rmsp(const float* p, int n) {
    if (n <= 0) return 0;
    return l2p(p, n) / std::sqrt((double)n);
}
static bool vec_ok(const std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); i++) if (!std::isfinite(v[i])) return false;
    return true;
}

// Peak RSS (MB). ru_maxrss bersifat monoton (puncak), cocok untuk deteksi F6.
static double peak_rss_mb() {
#if defined(__linux__)
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return (double)ru.ru_maxrss / 1024.0;          // Linux: kB
#elif defined(__APPLE__)
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return (double)ru.ru_maxrss / (1024.0 * 1024.0); // macOS: byte
#else
    return 0.0;
#endif
}

// [L4] Deteksi runtime apakah guard magnitudo (N7) benar-benar terkompilasi.
// Tidak me-reference MAGNITUDE_LIMIT secara langsung, jadi tidak memaksa
// simbol itu ada — cukup menguji perilaku finite_vector().
static bool engine_has_magnitude_guard() {
    std::vector<float> t(1, 1e30f);
    return !finite_vector(t);
}

static TestResult mk(const std::string& id, const std::string& name) {
    TestResult t; t.id = id; t.name = name; return t;
}
static void num(TestResult& t, const std::string& k, double v) {
    t.nums.push_back(std::make_pair(k, v));
}
static void finish(TestResult& t, double t_start) {
    t.seconds = elapsed() - t_start;
    g_rep.add(t);
    std::printf("[%s] %-34s %-4s  %6.1fs  %s\n",
                t.id.c_str(), t.name.c_str(), status_name(t.status),
                t.seconds, t.detail.c_str());
    std::fflush(stdout);
}
static void skip(const std::string& id, const std::string& name) {
    TestResult r = mk(id, name);
    r.status = ST_SKIP; r.detail = "budget waktu habis";
    g_rep.add(r);
}

void Report::add(const TestResult& t) { tests.push_back(t); }

void GradReport::merge(const GradReport& o) {
    checks += o.checks; fails += o.fails;
    if (o.max_rel > max_rel) { max_rel = o.max_rel; worst_tag = o.worst_tag; worst_idx = o.worst_idx; }
    for (size_t i = 0; i < o.bad.size(); i++) bad.push_back(o.bad[i]);
    for (size_t i = 0; i < o.top.size(); i++) top.push_back(o.top[i]);
    for (size_t i = 0; i < top.size(); i++)
        for (size_t j = i + 1; j < top.size(); j++)
            if (top[j].rel > top[i].rel) { GradItem tmp = top[i]; top[i] = top[j]; top[j] = tmp; }
    if (top.size() > 8) top.resize(8);
}

