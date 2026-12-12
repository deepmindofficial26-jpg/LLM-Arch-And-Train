// =============================================================================
//  [STE-3 K1/§8] RESOLUSI & ENVELOPE — diisi planner (C).
//  Default = perilaku lama, TAPI tanpa skip: setiap pertanyaan tetap diajukan.
//  g_env_deadline[sec]: 0 = tanpa batas. sec 0=A 1=B 2=C 3=D 4=E.
//  g_forecast: grid konvergensi (§S2) hanya jalan bila true (run terpisah).
// =============================================================================
struct StressRes {
    int l3_epochs, l4_epochs, l4_samples, hr_epochs, hr_samples;
    int l5_epochs, pb_epochs, pair_epochs, curve_epochs, gen_epochs;
};
static StressRes g_res = {
    L3_EPOCHS, L4_MAX_EPOCHS, 0, SWEEP_EPOCHS, 0,
    L5_EPOCHS, L5_EPOCHS, L5B_EPOCHS, PROBE_EPOCHS, 10
};
static bool   g_forecast = false;
static double g_env_deadline[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };

struct EnvScope {
    double old;
    EnvScope(int sec) : old(g_train_deadline) {
        g_train_deadline = (sec >= 0 && sec < 5) ? g_env_deadline[sec] : 0.0;
    }
    ~EnvScope() { g_train_deadline = old; }
};

// [T11] Gerbang seksi membaca ENVELOPE, bukan budget global. Setiap penundaan
// wajib meninggalkan baris SKIP supaya cakupan bisa diaudit.
static bool env_over(int sec) {
    return (sec >= 0 && sec < 5 && g_env_deadline[sec] > 0.0 && elapsed() > g_env_deadline[sec]);
}

static int res_samples(int configured) {
    return configured > 0 ? configured : stress_max_samples();
}

// =============================================================================
