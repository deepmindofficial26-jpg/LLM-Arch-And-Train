#pragma once
// =============================================================================
//  spok_stress_lib.h — SPOK EXTREME STRESS ENGINE (STE-1)
//  FRAGMEN IMPLEMENTASI — BUKAN HEADER MANDIRI.
//
//  File ini HANYA boleh di-include oleh spok_stress.cpp, SETELAH:
//     1) #define main spok_engine_main_unused
//     2) #include "spok_xnor.cpp"
//     3) #undef main
//     4) #include "spok_stress.h"
//     5) #define SPOK_STRESS_ENGINE_READY
//
//  Isi: §B0 hook alokasi + §B..§F (mirror engine) + instrumen STE-3 + §N laporan.
//     §B0 PENGHITUNG ALOKASI GLOBAL (operator new/delete + histogram ukuran)
//     §B  UTILITAS DASAR
//     §B1 FLAG RUNTIME & TIER (ForceScope / AllocScope / PerfAcc / deadline)
//     §C  SETUP & MIRROR DATASET
//     §C1 TANGGA SKALA RUNTIME + N inti (core_param_count)
//     §D  EVALUASI TERDEKOMPOSISI + CE MURNI (ValMetrics)
//     §E  PROBE MODEL (parity gate vs engine)
//     §F  LOOP TRAINING CERMIN
//     §F1 INSTRUMEN PERFORMA (perf_forward / perf_train / perf_breakdown)
//     §F2 DETEKSI GENERIK (param_inventory / directional_probe / participation)
//     §F3 LEDGER BIAYA (alloc_calibrate / measure_primitives / cost_decompose
//         / redundancy_ledger / cache_pressure / predict_ok_share)
//     §F4 FIDELITAS ARAH & KONTRAK INIT (fidelity_probe / init_clip_audit)
//     §F5 KORPUS BERSTRUKTUR + ORACLE (gen_structured / oracle analitik & k-gram)
//     §F6 FIT HUKUM SKALA & PELATIH KONVERGEN (fit_power / fit_law / convergence)
//     §N  LAPORAN JSON (gates / runtime / scale / perf / cost / params / coverage)
//
//  STATUS: BUKAN pemindahan utuh. Ada logika baru berupa instrumen pengukuran,
//  korpus sintetis, dan fit hukum skala. Rumus ENGINE tidak diubah (K7):
//  instrumen hanya MEMBACA engine.
//
//  DELTA vs versi sebelumnya (sinkronisasi dengan engine R2 + N7):
//    L1  probe_model() menambahkan pos_embed ke input, PERSIS seperti
//        TransformerModel::forward. Tanpa ini probe menjalankan forward yang
//        BERBEDA dari engine begitu R2 aktif -> attn_ratio/gate_mean/ece salah.
//    L2  reset_optimizer() ikut me-reset m_pos_embed/v_pos_embed/pos_emb_b1t/
//        pos_emb_b2t. Wajib untuk higiene finite-difference & pengukuran P7.
//    L3  probe_model() melakukan parity-gate: menghitung ulang logit dari
//        hidden state probe lalu membandingkan dengan g_model.forward().
//        Selisih maksimum dilaporkan sebagai probe_parity_maxdiff di JSON.
//        Nilai > 1e-5 berarti probe TIDAK sinkron dengan engine.
//    L4  write_json() melaporkan pos_embed_floats + magnitude_guard +
//        probe_parity_maxdiff, agar R2/N7 bisa diverifikasi dari laporan
//        tanpa perlu grep source.
//
//  SYARAT ENGINE: file ini referencing g_model.pos_embed. Bila engine belum
//  memuat R2, kompilasi GAGAL di sini — itu pengaman, bukan bug.
// =============================================================================

#ifndef SPOK_STRESS_ENGINE_READY
#error "spok_stress_lib.h harus di-include dari spok_stress.cpp setelah engine dimuat"
#endif

#include <sys/stat.h>
#include <sys/types.h>
#include <cstring>
#include <ctime>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#ifdef _WIN32
#include <direct.h>
#endif

// =============================================================================
//  §B0 — PENGHITUNG ALOKASI GLOBAL  [Poin 3 & 4]
// -----------------------------------------------------------------------------
//  Mengganti operator new/delete global HANYA untuk binary stress test.
//  Engine tidak disentuh: setiap std::vector di dalam engine otomatis terhitung.
//  Matikan dengan -DSPOK_STRESS_NO_ALLOC_HOOK bila build memakai ASAN.
// =============================================================================
#include <new>
#include <cstdlib>

static unsigned long long g_alloc_calls = 0ULL;
static unsigned long long g_alloc_bytes = 0ULL;
static int  g_alloc_depth = 0;
static bool g_alloc_on    = false;

// [STE-3 §5.3] Histogram ukuran alokasi = sidik jari pemilik.
// Array tetap, tanpa alokasi di dalam hook (hook tidak boleh memanggil new).
static const int SPOK_ALLOC_CAP = 96;
static std::size_t        g_alloc_sz[SPOK_ALLOC_CAP];
static unsigned long long g_alloc_ct[SPOK_ALLOC_CAP];
static int g_alloc_nb = 0;

static void stress_alloc_note(std::size_t n) {
    for (int i = 0; i < g_alloc_nb; i++)
        if (g_alloc_sz[i] == n) { ++g_alloc_ct[i]; return; }
    if (g_alloc_nb < SPOK_ALLOC_CAP) {
        g_alloc_sz[g_alloc_nb] = n;
        g_alloc_ct[g_alloc_nb] = 1ULL;
        ++g_alloc_nb;
    }
}

#ifndef SPOK_STRESS_NO_ALLOC_HOOK
static void* stress_alloc(std::size_t n) {
    if (g_alloc_on) { ++g_alloc_calls; g_alloc_bytes += (unsigned long long)n; }
    if (g_alloc_on) stress_alloc_note(n);
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new(std::size_t n)                   { return stress_alloc(n); }
void* operator new[](std::size_t n)                 { return stress_alloc(n); }
void  operator delete(void* p) noexcept             { std::free(p); }
void  operator delete[](void* p) noexcept           { std::free(p); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    if (g_alloc_on) { ++g_alloc_calls; g_alloc_bytes += (unsigned long long)n; stress_alloc_note(n); }
    return std::malloc(n ? n : 1);
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    if (g_alloc_on) { ++g_alloc_calls; g_alloc_bytes += (unsigned long long)n; stress_alloc_note(n); }
    return std::malloc(n ? n : 1);
}
void operator delete(void* p, const std::nothrow_t&) noexcept   { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
#if __cplusplus >= 201402L
void operator delete(void* p, std::size_t) noexcept             { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept           { std::free(p); }
#endif
#endif // SPOK_STRESS_NO_ALLOC_HOOK

namespace stress {

