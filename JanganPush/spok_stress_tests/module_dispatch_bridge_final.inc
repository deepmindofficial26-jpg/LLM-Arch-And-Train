// =============================================================================
//  §E1 — PEMANGGIL MODUL BARU (bridge sampai dispatch cpp tersedia)
//  Urutan: instrumen murah dulu, tangga skala (mahal) terakhir.
// =============================================================================
static void level_extra() {
    level_perf();
    level_bottleneck();
    level_arch();
    level_invariants();
    level_cost_split();
    level_alloc_attrib();
    level_redundancy();
    level_bwd_phases();
    level_predict_share();
    level_cache_pressure();
    level_ladder();
    level_rungs_extra();
    level_lr_transfer();
    level_forecast();
}

