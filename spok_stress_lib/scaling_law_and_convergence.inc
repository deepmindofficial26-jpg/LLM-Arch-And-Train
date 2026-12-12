// =============================================================================
//  §F6 — FIT HUKUM SKALA & PELATIH KONVERGEN  [STE-3 §7.3–§7.8]
// =============================================================================

// y = a * x^b  (kuadrat terkecil log-log)
struct PowerFit {
    double a, b, r2, b_lo, b_hi; bool ok;
    PowerFit() : a(0), b(0), r2(0), b_lo(0), b_hi(0), ok(false) {}
};
static PowerFit fit_power(const std::vector<double>& x, const std::vector<double>& y) {
    PowerFit F;
    size_t n = std::min(x.size(), y.size());
    if (n < 2) return F;
    double sx = 0, sy = 0, sxx = 0, sxy = 0; size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        if (x[i] <= 0 || y[i] <= 0) continue;
        double lx = std::log(x[i]), ly = std::log(y[i]);
        sx += lx; sy += ly; sxx += lx*lx; sxy += lx*ly; m++;
    }
    if (m < 2) return F;
    double den = m * sxx - sx * sx;
    if (std::fabs(den) < 1e-12) return F;
    double b = (m * sxy - sx * sy) / den;
    double la = (sy - b * sx) / m;
    double my = sy / m, ssr = 0, sst = 0;
    for (size_t i = 0; i < n; i++) {
        if (x[i] <= 0 || y[i] <= 0) continue;
        double lx = std::log(x[i]), ly = std::log(y[i]);
        double pr = la + b * lx;
        ssr += (ly - pr) * (ly - pr); sst += (ly - my) * (ly - my);
    }
    F.a = std::exp(la); F.b = b;
    // [T9] interval kasar b: rentang slope dengan R2 dalam 0.02 dari terbaik
    {
        double best_r2 = (sst > 1e-12) ? 1.0 - ssr / sst : 0.0;
        F.b_lo = b; F.b_hi = b;
        for (int k = -60; k <= 60; k++) {
            double bb = b + 0.01 * k;
            double laa = (sy - bb * sx) / m, ss2 = 0;
            for (size_t i = 0; i < n; i++) {
                if (x[i] <= 0 || y[i] <= 0) continue;
                double pr = laa + bb * std::log(x[i]);
                double e = std::log(y[i]) - pr; ss2 += e * e;
            }
            double r2b = (sst > 1e-12) ? 1.0 - ss2 / sst : 0.0;
            if (r2b >= best_r2 - 0.02) {
                F.b_lo = std::min(F.b_lo, bb); F.b_hi = std::max(F.b_hi, bb);
            }
        }
    }
    F.r2 = (sst > 1e-12) ? 1.0 - ssr / sst : 0.0;
    F.ok = true;
    return F;
}

// L = E + A/N^alpha + B/D^beta  dengan E DIKETAHUI (oracle).
// Untuk (alpha,beta) tetap, persamaan LINEAR dalam (A,B) → grid 2D + solve 2×2.
struct LawFit {
    double E, A, alpha, B, beta, r2, rmse;
    double alpha_lo, alpha_hi, beta_lo, beta_hi;
    int n; bool ok;
    LawFit():E(0),A(0),alpha(0),B(0),beta(0),r2(0),rmse(0),
             alpha_lo(0),alpha_hi(0),beta_lo(0),beta_hi(0),n(0),ok(false){}
};

static LawFit fit_law(const std::vector<double>& Nv, const std::vector<double>& Dv,
                      const std::vector<double>& Lv, double E) {
    LawFit F; F.E = E;
    size_t n = std::min(Nv.size(), std::min(Dv.size(), Lv.size()));
    F.n = (int)n;
    if (n < 4) return F;
    double my = 0; size_t m = 0;
    for (size_t i = 0; i < n; i++) if (Nv[i] > 0 && Dv[i] > 0) { my += Lv[i] - E; m++; }
    if (m < 4) return F;
    my /= m;
    double sst = 0;
    for (size_t i = 0; i < n; i++) if (Nv[i] > 0 && Dv[i] > 0) { double t = Lv[i]-E-my; sst += t*t; }
    if (sst < 1e-12) return F;

    double best_ss = 1e300;
    for (int ia = 1; ia <= 40; ia++) {
        double al = 0.05 * ia;
        for (int ib = 1; ib <= 40; ib++) {
            double be = 0.05 * ib;
            double suu=0, suv=0, svv=0, suy=0, svy=0;
            for (size_t i = 0; i < n; i++) {
                if (Nv[i] <= 0 || Dv[i] <= 0) continue;
                double u = std::pow(Nv[i], -al), v = std::pow(Dv[i], -be), y = Lv[i]-E;
                suu += u*u; suv += u*v; svv += v*v; suy += u*y; svy += v*y;
            }
            double det = suu*svv - suv*suv;
            if (std::fabs(det) < 1e-30) continue;
            double A = (suy*svv - svy*suv) / det;
            double B = (svy*suu - suy*suv) / det;
            if (A <= 0 || B <= 0) continue;
            double ss = 0;
            for (size_t i = 0; i < n; i++) {
                if (Nv[i] <= 0 || Dv[i] <= 0) continue;
                double pr = A*std::pow(Nv[i],-al) + B*std::pow(Dv[i],-be);
                double e = (Lv[i]-E) - pr; ss += e*e;
            }
            if (ss < best_ss) {
                best_ss = ss; F.A = A; F.B = B; F.alpha = al; F.beta = be;
                F.r2 = 1.0 - ss/sst; F.rmse = std::sqrt(ss/m); F.ok = true;
            }
        }
    }
    if (!F.ok) return F;
    // interval kasar: rentang alfa/beta dengan R2 dalam 0.02 dari terbaik
    F.alpha_lo = F.alpha; F.alpha_hi = F.alpha;
    F.beta_lo  = F.beta;  F.beta_hi  = F.beta;
    double thr = F.r2 - 0.02;
    for (int ia = 1; ia <= 40; ia++) {
        double al = 0.05*ia;
        for (int ib = 1; ib <= 40; ib++) {
            double be = 0.05*ib;
            double suu=0, suv=0, svv=0, suy=0, svy=0;
            for (size_t i = 0; i < n; i++) {
                if (Nv[i] <= 0 || Dv[i] <= 0) continue;
                double u = std::pow(Nv[i],-al), v = std::pow(Dv[i],-be), y = Lv[i]-E;
                suu+=u*u; suv+=u*v; svv+=v*v; suy+=u*y; svy+=v*y;
            }
            double det = suu*svv - suv*suv;
            if (std::fabs(det) < 1e-30) continue;
            double A = (suy*svv - svy*suv)/det, B = (svy*suu - suy*suv)/det;
            if (A <= 0 || B <= 0) continue;
            double ss = 0;
            for (size_t i = 0; i < n; i++) {
                if (Nv[i] <= 0 || Dv[i] <= 0) continue;
                double pr = A*std::pow(Nv[i],-al) + B*std::pow(Dv[i],-be);
                double e = (Lv[i]-E)-pr; ss += e*e;
            }
            double r2 = 1.0 - ss/sst;
            if (r2 >= thr) {
                F.alpha_lo = std::min(F.alpha_lo, al); F.alpha_hi = std::max(F.alpha_hi, al);
                F.beta_lo  = std::min(F.beta_lo,  be); F.beta_hi  = std::max(F.beta_hi,  be);
            }
        }
    }
    return F;
}

static double law_predict(const LawFit& F, double N, double D) {
    if (!F.ok || N <= 0 || D <= 0) return 0.0;
    return F.E + F.A * std::pow(N, -F.alpha) + F.B * std::pow(D, -F.beta);
}

// Kalkulator kebutuhan data (§7.8): D_perlu ~ 20N
struct DataRequirement { double N, D_have, D_need, ratio; long max_identifiable_N; };
static DataRequirement data_requirement(double N, double D_have) {
    DataRequirement R;
    R.N = N; R.D_have = D_have; R.D_need = 20.0 * N;
    R.ratio = (R.D_need > 0) ? D_have / R.D_need : 0.0;
    R.max_identifiable_N = (long)(D_have / 20.0);
    return R;
}

// ---- Pelatih konvergensi: berhenti oleh PATIENCE, bukan epoch/jam ---------
struct ConvCfg {
    int   max_samples;     // 0 = semua
    int   patience;        // evaluasi tanpa perbaikan
    int   eval_every;
    int   eval_cap;
    float lr_mult;
    int   hard_epoch_cap;  // 0 = tanpa batas (pengaman saja)
    bool  use_holdout;
    ConvCfg() : max_samples(0), patience(10), eval_every(5), eval_cap(64),
                lr_mult(1.0f), hard_epoch_cap(0), use_holdout(true) {}
};

struct ConvOut {
    int epochs, evals, restores;
    double best_ce, last_ce, best_p, best_acc;
    bool converged, healthy, capped;
    double seconds; long tokens_seen, val_tokens;
    std::vector<double> ce_curve, p_curve, acc_curve;
    ConvOut() : epochs(0), evals(0), restores(0), best_ce(1e300), last_ce(0),
                best_p(0), best_acc(0), converged(false), healthy(true),
                capped(false), seconds(0), tokens_seen(0), val_tokens(0) {}
};

static ConvOut train_to_convergence(const ConvCfg& C) {
    ForceScope fs;                       // K1: tidak dipotong budget
    double old_deadline = g_train_deadline;
    g_train_deadline = 0.0;
    ConvOut O;
    double t0 = elapsed();
    int n = dataset_size();
    if (n <= 0) { g_train_deadline = old_deadline; return O; }
    int cap = (C.max_samples > 0) ? std::min(n, C.max_samples) : n;
    std::vector<int> pool;
    for (int i = 0; i < cap; i++) pool.push_back((int)((long long)i * n / cap));

    bool ho = C.use_holdout && !g_evalset.empty();
    int no_improve = 0;
    double best = 1e300;
    snapshot_save();
    reset_optimizer();

    int epoch = 0;
    while (true) {
        if (C.hard_epoch_cap > 0 && epoch >= C.hard_epoch_cap) { O.capped = true; break; }
        float lr = LR_INITIAL * C.lr_mult;
        if (epoch < WARMUP_EPOCHS)
            lr = (LR_WARM_START + (LR_INITIAL - LR_WARM_START) * ((float)epoch / WARMUP_EPOCHS)) * C.lr_mult;
        std::vector<int> ord = pool;
        std::mt19937 rng(SEED + epoch * 7777);
        std::shuffle(ord.begin(), ord.end(), rng);
        for (size_t i = 0; i < ord.size(); i++) {
            train_one(ds_get(ord[i]), lr);
            O.tokens_seen += ds_get(ord[i]).prefix_len;
        }
        epoch++; O.epochs = epoch;
        if (!g_model.params_healthy()) {
            O.healthy = false; snapshot_load(); O.restores++; reset_optimizer();
            no_improve++;
            if (no_improve >= C.patience) { O.converged = false; break; }   // [T6] tidak sehat != konvergen
            continue;
        }
        if ((epoch % std::max(1, C.eval_every)) != 0) continue;
        ValMetrics M = ho ? val_ce_holdout(C.eval_cap) : val_ce_train(C.eval_cap);
        O.evals++; O.val_tokens = M.tok_win;
        double ce = M.ce_win;
        O.ce_curve.push_back(ce); O.p_curve.push_back(M.p_win); O.acc_curve.push_back(M.acc_win);
        O.last_ce = ce;
        if (ce < best - 1e-6) {
            best = ce; O.best_ce = ce; O.best_p = M.p_win; O.best_acc = M.acc_win;
            no_improve = 0; snapshot_save();
        } else {
            no_improve++;
            if (no_improve >= C.patience) { O.converged = true; snapshot_load(); break; }
        }
    }
    if (O.best_ce > 1e299) O.best_ce = O.last_ce;
    O.seconds = elapsed() - t0;
    g_train_deadline = old_deadline;
    return O;
}

// ---- Sapuan LR (pengganti μP yang jujur, §7.7) ----------------------------
struct LrPoint { double lr, ce, p, acc; bool healthy; int epochs; };
// [A-DEAD] TIDAK dipakai jalur aktif. B memakai sweep_best_lr() sendiri yang
// mengunci L lewat gen_structured(..., MAXLEN, ...). Parameter L_fixed di sini
// TIDAK ditegakkan — jangan pakai fungsi ini untuk §7.7 tanpa perbaikan.
static std::vector<LrPoint> lr_sweep(const std::vector<double>& lrs,
                                     int epochs, int max_samples, int L_fixed) {
    std::vector<LrPoint> out;
    for (size_t i = 0; i < lrs.size(); i++) {
        reinit_model(); reset_optimizer();
        ConvCfg C;
        C.max_samples = max_samples;
        C.eval_every  = std::max(1, epochs);
        C.eval_cap    = 64;
        C.lr_mult     = (float)(lrs[i] / (double)LR_INITIAL);
        C.patience    = 1000000;            // jangan berhenti oleh patience
        C.hard_epoch_cap = std::max(1, epochs);
        C.use_holdout = true;
        ConvOut O = train_to_convergence(C);
        ValMetrics M = (!g_evalset.empty()) ? val_ce_holdout(64) : val_ce_train(64);
        LrPoint P; P.lr = lrs[i]; P.ce = M.ce_win; P.p = M.p_win; P.acc = M.acc_win;
        P.healthy = O.healthy; P.epochs = O.epochs;
        out.push_back(P);
        (void)L_fixed;   // L dikendalikan pemanggil lewat dataset; dicatat di laporan
    }
    return out;
}
