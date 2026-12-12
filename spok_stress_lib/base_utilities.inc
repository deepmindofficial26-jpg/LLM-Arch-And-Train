// =============================================================================
//  §B UTILITAS DASAR
// =============================================================================
static std::string g_outdir = OUT_DIR;
static std::chrono::steady_clock::time_point g_t0;
static double g_budget      = BUDGET_SECONDS;
static bool   g_quick       = false;
static int    g_eval_cap    = EVAL_CAP;   // bisa diturunkan per level (hemat waktu)
static Report g_rep;

// [L3] Selisih maksimum probe-forward vs engine-forward (parity gate).
// Diisi oleh probe_model(); dilaporkan di JSON. Harus ~0 bila probe sinkron.
static double g_probe_parity_maxdiff = 0.0;

