// =============================================================================
//  spok_stress.cpp — SPOK EXTREME STRESS ENGINE (STE-1)  [ORCHESTRATOR]
//
//  Build native:
//     g++ -O2 -std=c++11 spok_stress.cpp -o spok_stress
//  Build sanitizer (untuk F2):
//     g++ -O1 -g -std=c++11 -fsanitize=address,undefined spok_stress.cpp -o spok_stress_asan
//  Jalankan:
//     ./spok_stress                       (semua level, budget 7200s)
//     ./spok_stress --levels=0,1          (audit gradien saja)
//     ./spok_stress --budget=1800 --quick
//     ./spok_stress --levels=6            (uji generasi saja)
//     ./spok_stress --out=folder_lain
//
//  SYARAT: spok_xnor.cpp di folder ini adalah v5.1-MSP1 (meng-include
//  spok_modern.h). Bila masih v5.0, kompilasi gagal pada simbol
//  modern::AttentionKit / snapshot_expected_size — itu pengaman, bukan bug.
//
//  KONTRAK: tidak mengubah engine; tidak menulis BIN_PATH / VOCAB_PATH /
//  STATS_PATH / STOP_FLAG_PATH. Semua artefak ke spok_stress_data/.
//
//  SUSUNAN FILE (unity build — satu translation unit):
//     spok_stress.h        tipe publik + konstanta            (tidak diubah)
//     spok_stress_lib.h    §B §C §D §E §F §N                  (fragmen)
//     spok_stress_tests.h  §G §H §I §J §K §L §M               (fragmen)
//     spok_stress.cpp      §A §O  ← FILE INI, satu-satunya yang dikompilasi
//
//  URUTAN INCLUDE ADALAH KONTRAK KERAS. Setiap fragmen memeriksa penanda
//  fragmen sebelumnya dan berhenti dengan #error bila urutannya salah.
// =============================================================================

// -----------------------------------------------------------------------------
//  §A AKSES NON-INVASIF KE ENGINE
// -----------------------------------------------------------------------------
//  main() engine direname agar tidak bentrok dengan main() mesin uji, lalu
//  seluruh .cpp di-include sehingga semua static/struct engine terlihat.
//  Tidak ada satu baris pun engine yang diubah.
//
//  engine HARUS masuk tepat sekali di sini. Jangan pernah meng-include
//  spok_xnor.cpp dari fragmen mana pun (akan menghasilkan multiple definition
//  untuk seluruh fungsi extern "C" engine saat link).
// -----------------------------------------------------------------------------
#define main spok_engine_main_unused
#include "spok_xnor.cpp"
#undef main

#include "spok_stress.h"

// Penanda untuk spok_stress_lib.h: engine + tipe publik sudah siap.
#define SPOK_STRESS_ENGINE_READY 1

#include "spok_stress_lib.h"     // §B §C §D §E §F §N  (mendefinisikan SPOK_STRESS_LIB_READY)
#include "spok_stress_tests.h"   // §G §H §I §J §K §L §M (mendefinisikan SPOK_STRESS_TESTS_READY)

#ifndef SPOK_STRESS_TESTS_READY
#error "spok_stress_tests.h tidak termuat dengan benar"
#endif

namespace stress {

// =============================================================================
//  §O RUNNER / CLI
// =============================================================================

// =============================================================================
//  §O0 — PERENCANA CAKUPAN  [STE-3 Langkah 1 / Bagian 8]
// -----------------------------------------------------------------------------
//  K1: budget mengatur RESOLUSI, bukan pertanyaan mana yang diajukan.
//  Tidak ada skip level. Setiap seksi mendapat envelope sendiri; overflow
//  satu seksi TIDAK boleh meminjam jatah seksi lain (akar gagal run 12,1 jam).
//
//  BATAS JUJUR: jembatan T3 (level_extra() di akhir level3, berkas B) membuat
//  modul C-cost dan D-scaling dikirim bersama L3. Karena itu L3 ditempatkan
//  tepat setelah B-correctness, dan envelope C/D dihitung dari titik itu.
//  Urutan E-murah (L3/L5/L6) tetap mendahului E-mahal (L4).
// =============================================================================

// [FIX-C1] Deklarasi maju WAJIB. planner_write_coverage() memanggil
// level_enabled(), sedangkan definisinya berada SETELAH blok planner ini.
// Tanpa baris ini compiler melaporkan: use of undeclared identifier
// 'level_enabled'. Definisi di bawah tetap satu-satunya implementasi.
static bool level_enabled(int lvl, const std::vector<int>& sel);

// ---- manifest pertanyaan (TETAP, tidak bergantung budget) -------------------
struct ManifestRow {
    const char* tag;    // prefiks id uji
    const char* name;
    int sec;            // 0=A 1=B 2=C 3=D 4=E
    int level;          // level dispatch yang mengirim modul ini
};
static const ManifestRow MANIFEST[] = {
    { "L0.", "gates/parity",        0, 0 },
    { "L1.", "gradient audit",      1, 1 },
    { "L2.", "numeric/pathologic",  1, 2 },
    { "V.",  "invariant matrix",    1, 3 },
    { "X.",  "known-bug recheck",   1, 3 },
    { "P.",  "cost ledger",         2, 3 },
    { "B.",  "bottleneck",          2, 3 },
    { "S.",  "scaling/forecast",    3, 3 },
    { "L3.", "dataset capacity",    4, 3 },
    { "L5.", "interaction screen",  4, 5 },
    { "L6.", "generation",          4, 6 },
    { "L4.", "target/headroom",     4, 4 }
};
static const int MANIFEST_N = 12;

static const char* SEC_NAME[5] = {
    "A Gates", "B Correctness", "C Cost", "D Scaling", "E Capacity"
};

// ---- porsi envelope (Bagian 8.3). Jumlah = 1.00 ----------------------------
static double g_share[5]   = { 0.05, 0.20, 0.10, 0.25, 0.40 };
// E dipecah tiga fase: E1 = L3(+bridge), E2 = L5+L6, E3 = L4.
static double g_e_split[3] = { 0.15, 0.10, 0.15 };

static double g_resolution   = 1.0;
static bool   g_res_forced   = false;
static double g_cal_fwd_ms   = 0.0;
static double g_cal_train_ms = 0.0;
static int    g_cal_L        = 0;

struct SecStat {
    double t_start, allotted_s, used_s, deadline;
    int    rows, rows_skip;
    bool   entered, low_precision;
    SecStat() : t_start(0), allotted_s(0), used_s(0), deadline(0),
                rows(0), rows_skip(0), entered(false), low_precision(false) {}
};
static SecStat g_sec[5];

static int sec_of_id(const std::string& id) {
    if (id.compare(0, 3, "L0.") == 0) return 0;
    if (id.compare(0, 3, "L1.") == 0) return 1;
    if (id.compare(0, 3, "L2.") == 0) return 1;
    if (id.compare(0, 2, "V.")  == 0) return 1;
    if (id.compare(0, 2, "X.")  == 0) return 1;
    if (id.compare(0, 2, "P.")  == 0) return 2;
    if (id.compare(0, 2, "B.")  == 0) return 2;
    if (id.compare(0, 2, "S.")  == 0) return 3;
    return 4;
}

static int manifest_of_id(const std::string& id) {
    for (int i = 0; i < MANIFEST_N; i++)
        if (id.compare(0, std::strlen(MANIFEST[i].tag), MANIFEST[i].tag) == 0) return i;
    return -1;
}

// ---- tahap 0: kalibrasi biaya satuan --------------------------------------
static void planner_calibrate() {
    setup_fallback(); reinit_model(); reset_optimizer();
    g_cal_L = std::min(MAXLEN, 12);
    Sample s = make_probe_sample(distinct_ids(g_cal_L));
    const int R = 3;
    double f = 0, t = 0;
    for (int i = 0; i < R; i++) f += perf_forward(s).ms;
    for (int i = 0; i < R; i++) t += perf_train(s, 0.0f).ms;
    g_cal_fwd_ms   = f / R;
    g_cal_train_ms = t / R;
    // kalibrasi tidak boleh mencemari agregat performa yang dilaporkan
    stress_runtime_reset();
}

// ---- tahap 2: alokasi resolusi (lantai 1, bukan penghilangan uji) ----------
static void planner_init() {
    if (!g_res_forced) {
        if      (g_budget >= 10800.0) g_resolution = 1.00;
        else if (g_budget >=  5400.0) g_resolution = 0.75;
        else if (g_budget >=  2700.0) g_resolution = 0.50;
        else                          g_resolution = 0.25;
    }
    if (g_resolution < 0.10) g_resolution = 0.10;
    if (g_resolution > 4.00) g_resolution = 4.00;

    // resolusi menurunkan frekuensi/cakupan EVALUASI, bukan jumlah pertanyaan
    g_eval_every = (g_resolution >= 1.0) ? 1 : ((g_resolution >= 0.5) ? 2 : 5);
    g_train_cap  = (g_resolution >= 1.0) ? 0 : ((g_resolution >= 0.5) ? 64 : 32);
    g_eval_cap   = (g_resolution >= 1.0) ? EVAL_CAP : ((g_resolution >= 0.5) ? 64 : 32);

    const double r = g_resolution;
    g_res.l3_epochs    = std::max(1, (int)(L3_EPOCHS     * r));
    g_res.l4_epochs    = std::max(1, (int)(L4_MAX_EPOCHS * r));
    g_res.hr_epochs    = std::max(1, (int)(SWEEP_EPOCHS  * r));
    g_res.l5_epochs    = std::max(1, (int)(L5_EPOCHS     * r));
    g_res.pb_epochs    = std::max(1, (int)(L5_EPOCHS     * r));
    g_res.pair_epochs  = std::max(1, (int)(L5B_EPOCHS    * r));
    g_res.curve_epochs = std::max(1, (int)(PROBE_EPOCHS  * r));
    g_res.gen_epochs   = std::max(1, (int)(10            * r));
    g_res.l4_samples   = 0;   // 0 = pakai stress_max_samples()
    g_res.hr_samples   = 0;

    // mode prakiraan: grid konvergensi butuh porsi D jauh lebih besar
    if (g_forecast) {
        g_share[0] = 0.03; g_share[1] = 0.10; g_share[2] = 0.05;
        g_share[3] = 0.62; g_share[4] = 0.20;
        g_e_split[0] = 0.07; g_e_split[1] = 0.05; g_e_split[2] = 0.08;
    }
    for (int i = 0; i < 5; i++)
        g_sec[i].low_precision = (g_resolution < 1.0) || (g_eval_every > 1);
}

// ---- tahap 3: envelope per seksi (deadline absolut, tidak saling pinjam) ---
static void env_open(int sec, double share_override) {
    double share = (share_override > 0.0) ? share_override : g_share[sec];
    g_sec[sec].t_start    = elapsed();
    // [T13] seksi E dibuka tiga fase; jatahnya DIJUMLAH, bukan ditimpa.
    double phase_s = share * g_budget;
    if (sec == 4 && g_sec[4].entered) g_sec[4].allotted_s += phase_s;   // laporan: kumulatif
    else                              g_sec[sec].allotted_s = phase_s;
    g_sec[sec].deadline   = g_sec[sec].t_start + phase_s;               // jendela: fase ini saja
    g_sec[sec].entered    = true;
    g_env_deadline[sec]   = g_sec[sec].deadline;
}

// L3 mengirim bridge C-cost + D-scaling; ketiganya dibuka bersamaan dengan
// jendela berurutan agar C/D tetap punya jatah penuh setelah L3 selesai.
static void env_open_l3_bridge() {
    double now = elapsed();
    double e1 = g_e_split[0] * g_budget;
    double cc = g_share[2]   * g_budget;
    double dd = g_share[3]   * g_budget;
    g_sec[4].t_start = now; g_sec[4].allotted_s = e1;
    g_sec[4].deadline = now + e1; g_sec[4].entered = true;
    g_sec[2].t_start = now; g_sec[2].allotted_s = cc;
    g_sec[2].deadline = now + e1 + cc; g_sec[2].entered = true;
    g_sec[3].t_start = now; g_sec[3].allotted_s = dd;
    g_sec[3].deadline = now + e1 + cc + dd; g_sec[3].entered = true;
    g_env_deadline[4] = g_sec[4].deadline;
    g_env_deadline[2] = g_sec[2].deadline;
    g_env_deadline[3] = g_sec[3].deadline;
}

// ---- tahap 4: anotasi presisi + cakupan -----------------------------------
static void planner_collect() {
    for (size_t i = 0; i < g_rep.tests.size(); i++) {
        int s = sec_of_id(g_rep.tests[i].id);
        g_sec[s].rows++;
        g_sec[s].used_s += g_rep.tests[i].seconds;
        if (g_rep.tests[i].status == ST_SKIP) g_sec[s].rows_skip++;
    }
}

static void planner_write_coverage(const std::string& path,
                                   const std::vector<int>& sel) {
    int planned = 0, executed = 0;
    int rows_mod[MANIFEST_N]; int skip_mod[MANIFEST_N]; int live_mod[MANIFEST_N];
    for (int i = 0; i < MANIFEST_N; i++) { rows_mod[i] = 0; skip_mod[i] = 0; live_mod[i] = 0; }
    for (size_t i = 0; i < g_rep.tests.size(); i++) {
        int m = manifest_of_id(g_rep.tests[i].id);
        if (m < 0) continue;
        rows_mod[m]++;
        if (g_rep.tests[i].status == ST_SKIP) skip_mod[m]++;
        else live_mod[m]++;
    }
    for (int i = 0; i < MANIFEST_N; i++) {
        if (!level_enabled(MANIFEST[i].level, sel)) continue;
        planned++;
        // [C-R1] terjawab = ada baris NON-SKIP. Baris SKIP bukan jawaban.
        if (live_mod[i] > 0) executed++;
    }
    int rows_total = (int)g_rep.tests.size(), rows_skip = 0;
    for (size_t i = 0; i < g_rep.tests.size(); i++)
        if (g_rep.tests[i].status == ST_SKIP) rows_skip++;

    FILE* f = std::fopen(path.c_str(), "w");
    if (f) {
        std::fprintf(f, "{\n");
        std::fprintf(f, "  \"budget_s\": %.2f, \"resolution\": %.4f, \"forecast\": %s,\n",
                     g_budget, g_resolution, g_forecast ? "true" : "false");
        std::fprintf(f, "  \"eval_every\": %d, \"train_eval_cap\": %d, \"eval_cap\": %d,\n",
                     g_eval_every, train_eval_cap(), g_eval_cap);
        std::fprintf(f, "  \"calibration\": { \"L\": %d, \"ms_per_fwd\": %.4f, \"ms_per_train\": %.4f },\n",
                     g_cal_L, g_cal_fwd_ms, g_cal_train_ms);
        std::fprintf(f, "  \"planned\": %d, \"executed\": %d, \"skipped\": %d,\n",
                     planned, executed, planned - executed);
        std::fprintf(f, "  \"rows_total\": %d, \"rows_skipped\": %d,\n", rows_total, rows_skip);
        std::fprintf(f, "  \"sections\": [\n");
        for (int s = 0; s < 5; s++) {
            std::fprintf(f, "    { \"name\": \"%s\", \"share\": %.4f, \"allotted_s\": %.2f, "
                            "\"used_s\": %.2f, \"tests\": %d, \"skipped\": %d, "
                            "\"entered\": %s, \"low_precision\": %s }%s\n",
                         SEC_NAME[s], g_share[s], g_sec[s].allotted_s, g_sec[s].used_s,
                         g_sec[s].rows, g_sec[s].rows_skip,
                         g_sec[s].entered ? "true" : "false",
                         g_sec[s].low_precision ? "true" : "false",
                         (s + 1 < 5) ? "," : "");
        }
        std::fprintf(f, "  ],\n  \"modules\": [\n");
        int written = 0;
        for (int i = 0; i < MANIFEST_N; i++) {
            if (!level_enabled(MANIFEST[i].level, sel)) continue;
            if (written) std::fprintf(f, ",\n");
            std::fprintf(f, "    { \"tag\": \"%s\", \"name\": \"%s\", \"section\": %d, "
                            "\"rows\": %d, \"skipped\": %d, \"executed\": %s }",
                         MANIFEST[i].tag, MANIFEST[i].name, MANIFEST[i].sec,
                         rows_mod[i], skip_mod[i], rows_mod[i] > 0 ? "true" : "false");
            written++;
        }
        std::fprintf(f, "\n  ],\n");
        std::fprintf(f, "  \"notes\": [\n");
        std::fprintf(f, "    \"envelope per seksi tidak saling meminjam jatah\",\n");
        std::fprintf(f, "    \"multiplisitas biaya diturunkan ANALITIK, bukan dicegat\",\n");
        std::fprintf(f, "    \"bridge T3: L3 mengirim C-cost dan D-scaling dalam satu panggilan\"\n");
        std::fprintf(f, "  ]\n}\n");
        std::fclose(f);
    }
    std::printf("\n CAKUPAN: planned=%d executed=%d skipped=%d  |  baris uji=%d (SKIP=%d)\n",
                planned, executed, planned - executed, rows_total, rows_skip);
    std::printf(" resolusi=%.2f  eval_every=%d  train_cap=%d  forecast=%s\n",
                g_resolution, g_eval_every, train_eval_cap(), g_forecast ? "YA" : "tidak");
    std::printf(" kalibrasi L=%d: fwd=%.2fms train=%.2fms\n",
                g_cal_L, g_cal_fwd_ms, g_cal_train_ms);
    std::printf(" envelope per seksi (jatah / terpakai / uji / presisi):\n");
    for (int s = 0; s < 5; s++) {
        std::printf("   %-14s %7.0fs / %7.0fs  %3d uji  %s%s\n",
                    SEC_NAME[s], g_sec[s].allotted_s, g_sec[s].used_s, g_sec[s].rows,
                    g_sec[s].low_precision ? "low_precision" : "full_precision",
                    g_sec[s].entered ? "" : "  (tidak dimasuki)");
    }
    if (planned - executed > 0)
        std::printf(" PERINGATAN: %d pertanyaan tidak terjawab pada run ini.\n",
                    planned - executed);
}

static bool level_enabled(int lvl, const std::vector<int>& sel) {
    if (sel.empty()) return true;
    for (size_t i = 0; i < sel.size(); i++) if (sel[i] == lvl) return true;
    return false;
}

int run_stress(int argc, char** argv) {
    g_t0 = std::chrono::steady_clock::now();
    std::vector<int> sel;
    bool budget_set = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--budget=", 0) == 0) { g_budget = std::atof(a.c_str() + 9); budget_set = true; }
        else if (a.rfind("--out=", 0) == 0) { g_outdir = a.substr(6); }
        else if (a == "--quick") { g_quick = true; if (!budget_set) g_budget = 1800.0; }
        else if (a == "--forecast") { g_forecast = true; if (!budget_set) g_budget = 43200.0; }
        else if (a.rfind("--resolution=", 0) == 0) {
            g_resolution = std::atof(a.c_str() + 13);
            g_res_forced = true;
        }
        else if (a.rfind("--levels=", 0) == 0) {
            std::string s = a.substr(9);
            size_t p = 0;
            while (p <= s.size()) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                std::string tok = s.substr(p, q - p);
                if (!tok.empty()) sel.push_back(std::atoi(tok.c_str()));
                if (q == s.size()) break;
                p = q + 1;
            }
        }
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: spok_stress [--budget=SEC] [--levels=0,1,2,3,4,5,6] [--quick] [--out=DIR]\n"
                        "                   [--forecast] [--resolution=R]\n"
                        "  --forecast    : jalankan grid konvergensi + hukum skala (run terpisah, ~8 jam)\n"
                        "  --resolution=R: pengali resolusi 0.10..4.00 (default: diturunkan dari budget)\n"
                        "  cakupan TETAP; resolusi hanya mengatur repetisi/frekuensi evaluasi\n");
            return 0;
        }
    }
    if (g_budget < 60.0) g_budget = 60.0;
    ensure_dir(g_outdir);
    planner_init();

    std::printf("================================================================\n");
    std::printf(" SPOK EXTREME STRESS ENGINE (STE-1)  |  budget %.0fs  |  out=%s\n",
                g_budget, g_outdir.c_str());
    std::printf(" host: v5.1-MSP1  MAXLEN=%d DIM=%d BLOCKS=%d HEADS=%d FFN=%d\n",
                MAXLEN, DIM, N_BLOCKS, GQA_HEADS, FFN_DIM);
    std::printf(" metric penentu: acc_window  |  pembanding: acc_all\n");
    std::printf(" engine tidak diubah; file pengguna tidak ditulis.\n");
    std::printf(" mode=%s  resolusi=%.2f  envelope A%.0f%% B%.0f%% C%.0f%% D%.0f%% E%.0f%%\n",
                g_forecast ? "FORECAST" : "FULL", g_resolution,
                100.0 * g_share[0], 100.0 * g_share[1], 100.0 * g_share[2],
                100.0 * g_share[3], 100.0 * g_share[4]);
    std::printf("================================================================\n");

    // [G1/G2 ditutup] Tidak ada skip level. Setiap pertanyaan selalu diajukan;
    // resolusi yang berkurang, bukan barisnya. Envelope menahan overflow.
    planner_calibrate();

    bool go = true;

    // ---- A. Gates (wajib; gagal -> seluruh run batal) ----------------------
    if (level_enabled(0, sel)) {
        env_open(0, 0.0);
        EnvScope ev(0);
        go = level0();
    }

    // ---- B. Correctness: audit gradien + numerik patologis -----------------
    if (go && (level_enabled(1, sel) || level_enabled(2, sel))) {
        env_open(1, 0.0);
        EnvScope ev(1);
        if (level_enabled(1, sel)) go = level1();
        if (go && level_enabled(2, sel)) level2();
    }

    // ---- E1 + C-cost + D-scaling (satu panggilan lewat bridge T3) ----------
    // L3 = kapasitas dataset (E-murah). Bridge di dalamnya mengirim
    // P/B (C-cost) lalu V/S (D-scaling) dengan envelope masing-masing.
    if (go && level_enabled(3, sel)) {
        env_open_l3_bridge();
        EnvScope ev(4);
        level3();
    }

    // ---- E2: interaksi MSP-1 + generasi (murah, sebelum E-mahal) -----------
    if (go && (level_enabled(5, sel) || level_enabled(6, sel))) {
        env_open(4, g_e_split[1]);
        EnvScope ev(4);
        if (level_enabled(5, sel)) level5();
        if (level_enabled(6, sel)) level_gen();
    }

    // ---- E3: tangga target + headroom + kurva (paling mahal, terakhir) -----
    if (go && level_enabled(4, sel)) {
        env_open(4, g_e_split[2]);
        EnvScope ev(4);
        level4();
    }

    g_train_deadline = 0.0;
    g_rep.total_seconds = elapsed();
    int np = 0, nf = 0, nw = 0, ns = 0;
    for (size_t i = 0; i < g_rep.tests.size(); i++) {
        switch (g_rep.tests[i].status) {
            case ST_PASS: np++; break;
            case ST_FAIL: nf++; break;
            case ST_WARN: nw++; break;
            default: ns++; break;
        }
    }
    planner_collect();
    planner_write_coverage(sp("coverage.json"), sel);
    {
        int pl = 0, ex = 0, live_mod[MANIFEST_N];
        for (int i = 0; i < MANIFEST_N; i++) live_mod[i] = 0;
        for (size_t i = 0; i < g_rep.tests.size(); i++) {
            int m = manifest_of_id(g_rep.tests[i].id);
            if (m >= 0 && g_rep.tests[i].status != ST_SKIP) live_mod[m]++;
        }
        for (int i = 0; i < MANIFEST_N; i++) {
            if (!level_enabled(MANIFEST[i].level, sel)) continue;
            pl++; if (live_mod[i] > 0) ex++;
        }
        g_cov_planned = pl; g_cov_executed = ex; g_cov_skipped = pl - ex;
    }
    std::string rp = sp(REPORT_NAME);
    bool wrote = g_rep.write_json(rp);

    std::printf("\n================================================================\n");
    std::printf(" RINGKASAN: PASS=%d FAIL=%d WARN=%d SKIP=%d  (%.1f menit)\n",
                np, nf, nw, ns, g_rep.total_seconds / 60.0);
    std::printf(" gradien: %d pemeriksaan, %d gagal, max rel=%.4g\n",
                g_rep.grad.checks, g_rep.grad.fails, g_rep.grad.max_rel);
    if (g_rep.aborted) std::printf(" ABORT: %s\n", g_rep.abort_reason.c_str());
    if (!g_rep.headroom.empty()) {
        std::printf(" headroom:\n");
        for (size_t i = 0; i < g_rep.headroom.size(); i++) {
            const HeadroomResult& h = g_rep.headroom[i];
            std::printf("   %-14s operasi=%-8g ambang=%-8g headroom=%.3gx %s\n",
                        h.axis.c_str(), h.operating, h.threshold, h.headroom,
                        h.found ? "(patah)" : "(belum patah)");
        }
    }
    if (!g_rep.findings.empty()) {
        std::printf(" temuan:\n");
        for (size_t i = 0; i < g_rep.findings.size(); i++)
            std::printf("   - %s\n", g_rep.findings[i].c_str());
    }
    std::printf(" laporan: %s  (%s)\n", rp.c_str(), wrote ? "tertulis" : "GAGAL ditulis");
    std::printf("================================================================\n");
    return nf == 0 ? 0 : 1;
}

} // namespace stress

int main(int argc, char** argv) { return stress::run_stress(argc, argv); }
// =============================================================================
//  AKHIR spok_stress.cpp
// =============================================================================

