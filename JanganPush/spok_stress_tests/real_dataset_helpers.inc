#pragma once
// =============================================================================
//  spok_stress_tests.h — SPOK EXTREME STRESS ENGINE (STE-1)
//  FRAGMEN IMPLEMENTASI — BUKAN HEADER MANDIRI.
//
//  File ini HANYA boleh di-include oleh spok_stress.cpp, SETELAH
//  spok_stress_lib.h (butuh §B..§F + §N).
//
//  Isi = pemindahan UTUH dari spok_stress.cpp versi satu-file:
//     §G L0 — PARITAS & INVARIAN
//     §H L1 — AUDIT GRADIEN PENUH
//     §I L2 — NUMERIK & INPUT PATOLOGIS
//     §J L3 — DATASET SINTETIS & KAPASITAS
//     §K L4 — TANGGA TARGET, P5/P6/P7, HEADROOM, KURVA
//     §L L5 — SKRINING INTERAKSI (flag runtime kit)
//     §M L6 — GENERASI (F8) & DISKONTINUITAS JENDELA (P11)
//
//  DELTA vs versi sebelum.nya (langkah A):
//    A1  Tambah setup_for_stress() + stress_max_samples() — memakai dataset
//        nyata dari DATASET_DIR bila tersedia, fallback kalau tidak.
//    A2  Generator Plackett-Burman 12-run diganti Paley panjang-11
//        (gen[11] bukan gen[5]) → 12 konfigurasi unik, bukan 6.
//    A3  L2.N7: finding eksplisit bahwa kanal bobot rusak 1e30 TIDAK pernah
//        pulih oleh Adam (weight_clip hanya ±5 per langkah).
//    A4  Lima label laporan diperbaiki:
//          - seq_len headroom found=false (sebelumnya keliru true)
//          - label_noise headroom dihitung sebagai ambang absolut
//          - patience operating point = PATIENCE dari config (15)
//          - L3.big "dedup_sentences" diganti "train_sentences"
//
//  DELTA STE-2 (lima poin pengguna):
//    T2  Modul P (profil throughput+alokasi), B (lokalisasi bottleneck),
//        X (5 bug arsitektur dasar), S (tangga skala runtime 6 rung).
//    T3  level_extra() dipanggil di akhir L3 sebagai bridge sampai
//        spok_stress.cpp punya dispatch --levels=7 sendiri.
//    T4/T5  L4.tgt.nominal & impossible = tier TERJAMIN (ForceScope).
//    T6  L4.curve = tier TERJAMIN.
//    T7/T8  L5 A/B all-on vs legacy dijalankan LEBIH DULU, tier TERJAMIN.
//    T9  L6 (F8 + P11) = tier TERJAMIN.
// =============================================================================

#ifndef SPOK_STRESS_LIB_READY
#error "spok_stress_tests.h harus di-include SETELAH spok_stress_lib.h"
#endif

namespace stress {

// =============================================================================
//  §B-helper — DATASET NYATA (A1)
// =============================================================================
//  Pakai dataset dari DATASET_DIR (944 sampel di mesin pengguna) bila ada;
//  kalau folder kosong/tidak ada, turun ke fallback CORPUS 20 kalimat.
//  Digunakan oleh L4 (target/headroom/curve) dan L5 (PB screening).
//  L3 tetap memakai dataset sintetis per-kasus (sudah benar).
// =============================================================================
static bool has_real_dataset() {
    std::vector<std::vector<std::string> > s = read_dataset_folder();
    return !s.empty();
}

static void setup_for_stress() {
    std::vector<std::vector<std::string> > s = read_dataset_folder();
    if (!s.empty()) {
        setup_sentences(s);
    } else {
        setup_fallback();
    }
}

// Subsample dinamis: dataset kecil pakai semua, dataset besar subsample agar
// L4/L5 selesai dalam budget. Batas 96 sampel ≈ 3–5× corpus fallback.
static int stress_max_samples() {
    int n = dataset_size();
    if (n <= 0) return 1;
    if (n <= 48) return n;
    return std::min(n, 96);
}
// [E1] Deklarasi maju WAJIB. level_extra() dipanggil di akhir level3() (§J),
// sedangkan definisinya ada di §E1 (setelah §J). Tanpa baris ini compiler
// melaporkan: use of undeclared identifier 'level_extra'.
static void level_extra();

