#pragma once
// =============================================================================
//  spok_stress.h
//  SPOK — EXTREME STRESS ENGINE (STE-1)
//  Host   : spok_xnor.cpp v5.1-MSP1 + spok_modern.h + spok_config.h
//  Sifat  : native-only, C++11, single translation unit bersama spok_stress.cpp
//
// =============================================================================
//  §0 KONTRAK MESIN UJI (tidak boleh dilanggar)
// =============================================================================
//  T1. NOL EDIT ENGINE. spok_xnor.cpp / spok_modern.h / spok_config.h tidak
//      diubah sebaris pun. Akses internal diperoleh dengan merename main()
//      engine lalu meng-include .cpp-nya (lihat spok_stress.cpp §A).
//  T2. NOL TULIS KE FILE PENGGUNA. Mesin ini TIDAK memanggil spok_init(),
//      spok_train_converge(), write_training_stats(), atau menulis ke
//      BIN_PATH / VOCAB_PATH / STATS_PATH / STOP_FLAG_PATH.
//      Semua artefak uji masuk ke OUT_DIR ("spok_stress_data").
//  T3. FAIL-FAST BERJENJANG. L0 gagal -> L1..L5 dibatalkan.
//      L1 gagal -> L2..L5 dibatalkan, laporan gradien dicetak, TIDAK ada
//      perbaikan file yang ditulis (menunggu keputusan pengguna).
//  T4. SETIAP UJI MEMULIHKAN STATE. Fault injection selalu dipasangkan dengan
//      snapshot_save/load. Tidak ada uji yang meninggalkan model rusak untuk
//      uji berikutnya.
//  T5. ANGGARAN WAKTU KERAS. Setiap uji memeriksa sisa waktu; bila habis,
//      status SKIP (bukan FAIL) dan laporan tetap ditulis lengkap.
//
// =============================================================================
//  §1 DEFINISI METRIK (presisi, bukan perkiraan)
// =============================================================================
//  Sampel jendela (long-chain) dibangun oleh host dengan pola:
//     ids     = [w0, w1, w_start, w_{start+1}, ...]
//     targets = [w1, w_start, w_{start+1}, ...]
//  Konsekuensi yang TERUKUR, bukan dugaan:
//    • posisi 0 : pasangan (w0 -> w1) IDENTIK di semua jendela satu kalimat
//                 -> sangat mudah dihafal, mendominasi acc_all.
//    • posisi 1 : target = w_start, yaitu LOMPATAN yang tidak dapat diturunkan
//                 dari konteks lokal -> tugas struktural mustahil.
//    • posisi>=2: next-word sejati di dalam jendela.
//  Maka:
//    acc_all      = metrik host (semua posisi, semua sampel)      [pembanding]
//    acc_sink     = posisi 0..S-1 pada sampel jendela             [diagnostik]
//    acc_window   = SEMUA posisi lain                             [PENENTU LULUS]
//    acc_holdout  = acc_window pada kalimat yang TIDAK dilatih    [generalisasi]
//  Flag "sampel jendela" dicatat EKSAK oleh mirror builder (§C), bukan ditebak
//  dari prefix_len, sehingga tidak ada ambiguitas untuk kalimat tepat 12 kata.
//
// =============================================================================
//  §2 KODE KEGAGALAN (disepakati pengguna)
// =============================================================================
//  F1 non-finite params/loss/grad lolos guard
//  F2 crash / UB / out-of-bounds
//  F3 gradient check rel-error > FD_TOL
//  F4 akurasi turun >20% relatif setelah snapshot restore
//  F5 bin roundtrip: prediksi sebelum != sesudah
//  F6 memori naik >2x setelah N epoch
//  F7 restore-loop: jumlah restore > 1/2 jumlah epoch
//  F8 generasi memancarkan <pad>/<unk> atau repetisi >50%
//  Soft signal (WARN, bukan gagal): S1 atensi kolaps, S2 gate mean<0.10,
//  S3 sink mass>0.80, S4 cap saturasi>20%, S5 clip-fraksi>30%, S6 ECE>0.15,
//  S7 topic-bleed>10%.
//
// =============================================================================
//  §3 LEVEL
// =============================================================================
//  L0 paritas & invarian   L1 audit gradien penuh   L2 numerik & input patologis
//  L3 kapasitas & data     L4 tangga target + headroom   L5 interaksi komponen
// =============================================================================

#include <string>
#include <vector>
#include <cstdint>
#include <cmath>
#include "spok_config.h"

namespace stress {

// -----------------------------------------------------------------------------
//  §4 KONSTANTA
// -----------------------------------------------------------------------------
static const char* OUT_DIR       = "spok_stress_data";
static const char* REPORT_NAME   = "stress_report.json";
static const char* CURVE_NAME    = "curves.json";

static constexpr double BUDGET_SECONDS   = 7200.0;  // 2 jam
static constexpr double RESERVE_SECONDS  = 120.0;   // sisa untuk tulis laporan
static constexpr int    SEED             = 42;

// Finite-difference
static constexpr float  FD_EPS_LAYER     = 1e-3f;
static constexpr float  FD_EPS_EMBED     = 3e-3f;
static constexpr float  FD_TOL           = 1e-2f;   // F3
static constexpr float  FD_TOL_LAYER     = 5e-3f;

// Budget epoch per level (dikalibrasi untuk 2 jam)
static constexpr int    L3_EPOCHS        = 4;
static constexpr int    L3_MAX_SAMPLES   = 48;
static constexpr int    L4_MAX_EPOCHS    = 60;
static constexpr int    L4_MAX_SAMPLES   = 64;
static constexpr int    L5_EPOCHS        = 25;
static constexpr int    L5B_EPOCHS       = 20;
static constexpr int    SWEEP_EPOCHS     = 12;
static constexpr int    PROBE_EPOCHS     = 30;
static constexpr int    EVAL_CAP         = 256;     // batas sampel evaluasi

// Ambang soft signal
static constexpr float  S1_ATTN_RATIO    = 0.05f;
static constexpr float  S2_GATE_MEAN     = 0.10f;
static constexpr float  S3_SINK_MASS     = 0.80f;
static constexpr float  S4_CAP_SAT       = 0.20f;
static constexpr float  S5_CLIP_FRAC     = 0.30f;
static constexpr float  S6_ECE           = 0.15f;
static constexpr float  S7_BLEED         = 0.10f;

// Ambang F4 / F7
static constexpr float  F4_KEEP_RATIO    = 0.80f;
static constexpr float  F7_RESTORE_RATIO = 0.50f;

// -----------------------------------------------------------------------------
//  §5 TIPE
// -----------------------------------------------------------------------------
enum Status { ST_PASS = 0, ST_FAIL = 1, ST_WARN = 2, ST_SKIP = 3 };

inline const char* status_name(Status s) {
    switch (s) {
        case ST_PASS: return "PASS";
        case ST_FAIL: return "FAIL";
        case ST_WARN: return "WARN";
        default:      return "SKIP";
    }
}

struct AccDecomp {
    long all_ok = 0,  all_tot = 0;
    long sink_ok = 0, sink_tot = 0;
    long win_ok = 0,  win_tot = 0;
    long p0_ok = 0,   p0_tot = 0;
    long p1_ok = 0,   p1_tot = 0;
    double acc_all()     const { return all_tot  ? (double)all_ok  / all_tot  : 0.0; }
    double acc_sink()    const { return sink_tot ? (double)sink_ok / sink_tot : 0.0; }
    double acc_window()  const { return win_tot  ? (double)win_ok  / win_tot  : 0.0; }
    double acc_p0()      const { return p0_tot   ? (double)p0_ok   / p0_tot   : 0.0; }
    double acc_p1()      const { return p1_tot   ? (double)p1_ok   / p1_tot   : 0.0; }
    double inflation()   const { return acc_all() - acc_window(); }
};

struct GradItem {
    std::string tag;
    int    idx = 0;
    float  ana = 0.f, num = 0.f, rel = 0.f;
};

struct GradReport {
    int   checks = 0, fails = 0;
    float max_rel = 0.f;
    std::string worst_tag;
    int   worst_idx = 0;
    std::vector<GradItem> bad;      // semua yang gagal
    std::vector<GradItem> top;      // 8 error terbesar (lolos maupun tidak)
    void merge(const GradReport& o);
};

struct BlockProbe {
    double rms_in = 0, rms_attn = 0, rms_ffn = 0, rms_out = 0;
    double attn_ratio = 0, ffn_ratio = 0;
    double gate_mean = 1, gate_min = 1;
    double sink_mass = 0;
    double decay_floor_frac = 0;
    double cap_sat_frac = 0;
    double ls_attn_mean = 0, ls_ffn_mean = 0, ls_max = 0;
};

struct ModelProbe {
    std::vector<BlockProbe> blocks;
    double clip_frac = 0;
    double max_abs_param = 0;
    bool   finite = true;
    double ece = 0;
    double maxp_mean = 0;
    double conf_below_gate = 0;
};

struct TrainCfg {
    float target        = 0.90f;
    int   max_epochs    = 60;
    int   max_samples   = 64;
    float lr_mult       = 1.0f;
    float oversample    = 2.0f;
    int   patience      = PATIENCE;
    float role_mult     = 1.0f;
    bool  window_metric = true;
    int   seed          = SEED;
    bool  track_curve   = false;
};

struct TrainOut {
    bool   reached = false;
    int    epochs_run = 0, epochs_to_target = -1;
    int    restores = 0, restarts = 0, unhealthy = 0;
    double best = 0, best_all = 0, last_window = 0, last_all = 0, last_loss = 0;
    int    fail = 0;                 // 0 / 4 / 7 / 1
    double seconds = 0;
    std::vector<double> win_curve, all_curve, loss_curve;
    std::vector<double> gate_curve, sink_curve, attn_curve, qmove_curve;
};

struct HeadroomResult {
    std::string axis;
    double operating = 0, threshold = 0, headroom = 0;
    bool   found = false;
    int    fail = 0;
    std::string note;
};

struct TestResult {
    std::string id, name, detail;
    Status status = ST_PASS;
    int    fail = 0;
    double seconds = 0;
    // angka kunci yang ikut masuk JSON
    std::vector<std::pair<std::string, double> > nums;
};

struct Report {
    std::vector<TestResult>      tests;
    std::vector<HeadroomResult>  headroom;
    std::vector<std::string>     findings;
    GradReport                   grad;
    double total_seconds = 0;
    bool   aborted = false;
    std::string abort_reason;
    void add(const TestResult& t);
    bool write_json(const std::string& path) const;
};

// -----------------------------------------------------------------------------
//  §6 API (diimplementasikan di spok_stress.cpp)
// -----------------------------------------------------------------------------
int  run_stress(int argc, char** argv);

} // namespace stress
// =============================================================================
//  AKHIR spok_stress.h
// =============================================================================
