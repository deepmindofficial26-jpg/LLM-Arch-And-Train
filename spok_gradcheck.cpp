// =========================================================
// spok_gradcheck.cpp — Gradient Checking SPOK v5.0 (corrected)
// Cakupan PERSIS dokumentasi audit Bagian VIII §19 (A–D) + §1.4:
//   A. SiLU   : forward SiLU, turunan SiLU (-5,-1,0,1,5),
//               gradient cabang pertama, gradient cabang gate,
//               gradient gabungan menuju input FFN.
//   B. QK-Norm: gradient Query, Key, gamma Query, gamma Key
//               (sequence kecil, satu head) + satu langkah bias
//               correction (§2.2/§2.5).
//   C. RMSNorm: gradient Input, gradient Gamma, cek Output forward.
//   D. LayerScale: gradient Attention Scale, gradient FFN Scale,
//               gradient residual input.
//
// KRITERIA (§19 REVISI):
//   rel_err = |ga-gn| / max(1e-6, |ga|+|gn|)   (rumus tetap)
//   LULUS FD float32  : rel_err <= 1e-2  ATAU  |ga-gn| <= atol(3e-5)
//   LULUS ref double  : rel_err <= 1e-4  (atol = 0, murni relatif)
//   atol = lantai noise absolut FD float32 terukur (~1e-5) + margin.
//   Kelulusan via atol ditandai [PASS*] dan dihitung terpisah.
//   Engine TIDAK diubah (§4.2: rumus LayerScale terbukti benar).
//
// Kompilasi (JANGAN pakai -ffast-math):
//   g++ -O2 -std=c++17 spok_gradcheck.cpp -o spok_gradcheck
//   ./spok_gradcheck
// =========================================================

#define main spok_xnor_main_unused
#include "spok_xnor.cpp"
#undef main

#include <functional>

static int gc_pass = 0, gc_fail = 0, gc_pass_atol = 0;

// Rumus relative error PERSIS dokumentasi §19 (tidak diubah).
static double gc_rel_err(double ga, double gn) {
    return std::fabs(ga - gn) / std::max(1e-6, std::fabs(ga) + std::fabs(gn));
}

// [§19 revisi] tol = toleransi relatif; atol = lantai noise absolut
// (hanya untuk FD float32; 0 untuk uji referensi double).
static void gc_check(const char* name, int idx, double ga, double gn,
                     double tol, double atol = 0.0) {
    double ae = std::fabs(ga - gn);
    double e  = gc_rel_err(ga, gn);
    bool finite = std::isfinite(ga) && std::isfinite(gn);
    bool ok_rel = (e <= tol);
    bool ok_abs = (atol > 0.0) && (ae <= atol);
    bool ok = finite && (ok_rel || ok_abs);
    if (ok) { gc_pass++; if (!ok_rel) gc_pass_atol++; }
    else    { gc_fail++; }
    const char* tag = ok ? (ok_rel ? "PASS" : "PASS*") : "FAIL";
    printf("  [%s] %-34s idx=%-3d  analitik=% .8e  numerik=% .8e  rel_err=%.3e  abs_err=%.3e\n",
           tag, name, idx, ga, gn, e, ae);
}

static void gc_check_bool(const char* name, bool ok, double got, double expect) {
    if (ok) gc_pass++; else gc_fail++;
    printf("  [%s] %-34s        got=%.8e  expect=%.8e\n",
           ok ? "PASS" : "FAIL", name, got, expect);
}

static double gc_silu_ref(double x) {
    double s;
    if (x >= 0.0) { double z = std::exp(-x); s = 1.0 / (1.0 + z); }
    else          { double z = std::exp(x);  s = z / (1.0 + z); }
    return x * s;
}

static constexpr double GC_TOL_REF = 1e-4;  // referensi double (murni relatif)
static constexpr double GC_TOL_FD  = 1e-2;  // FD float32 (relatif)
static constexpr double GC_ATOL_FD = 3e-5;  // [§19 revisi] lantai noise absolut FD float32
static constexpr float  GC_LR_FIX  = 0.05f; // lr>0 utk uji "gamma lama" (B,C)
static constexpr float  GC_H_FLOAT = 5e-3f; // FD input/aktivasi (gradient besar)
static constexpr float  GC_H_SCALE = 2e-2f; // FD parameter skala (gradient kecil)

// =========================================================
// A. SiLU / SwiGLU  (§1.4 + §19.A)
// =========================================================
static void test_A_silu() {
    printf("\n=== A. SiLU / SwiGLU (dok §1.4, §19.A) ===\n");
    const float pts[5] = {-5.0f, -1.0f, 0.0f, 1.0f, 5.0f};

    // A1. Forward SiLU vs referensi double (murni relatif, atol=0).
    for (int i = 0; i < 5; i++) {
        double ga = (double)FeedForward::silu(pts[i]);
        double gn = gc_silu_ref((double)pts[i]);
        gc_check("A1 forward SiLU", i, ga, gn, GC_TOL_REF);
    }

    std::mt19937 rng(42);
    FeedForward ffn; ffn.init(1, 5, rng);
    std::fill(ffn.fc1.w.begin(), ffn.fc1.w.end(), 0.0f);
    ffn.fc1.bias = {-5.0f, -1.0f, 0.0f, 1.0f, 5.0f};
    std::fill(ffn.gate.w.begin(), ffn.gate.w.end(), 0.0f);
    std::fill(ffn.gate.bias.begin(), ffn.gate.bias.end(), 1.0f);
    std::fill(ffn.fc2.w.begin(), ffn.fc2.w.end(), 1.0f);
    ffn.fc2.bias[0] = 0.0f;

    float x[1] = {1.0f}, go[1] = {1.0f};
    std::vector<float> hid(5), out(1);
    auto probe_loss = [&]() -> double {
        ffn.forward(x, out.data(), hid);
        return (double)out[0];
    };

    double fd_branch1[5], fd_gate[5];
    for (int i = 0; i < 5; i++) {
        float orig = ffn.fc1.bias[i];
        ffn.fc1.bias[i] = orig + GC_H_FLOAT; double lp = probe_loss();
        ffn.fc1.bias[i] = orig - GC_H_FLOAT; double lm = probe_loss();
        ffn.fc1.bias[i] = orig;
        fd_branch1[i] = (lp - lm) / (2.0 * GC_H_FLOAT);

        orig = ffn.gate.bias[i];
        ffn.gate.bias[i] = orig + GC_H_FLOAT; lp = probe_loss();
        ffn.gate.bias[i] = orig - GC_H_FLOAT; lm = probe_loss();
        ffn.gate.bias[i] = orig;
        fd_gate[i] = (lp - lm) / (2.0 * GC_H_FLOAT);
    }

    ffn.forward(x, out.data(), hid);
    std::vector<float> gi_probe(5, 0.0f);
    ffn.backward(x, hid, go, gi_probe.data(), 0.0f);
    double inv1mb = 1.0 / (1.0 - (double)ADAM_BETA1);

    for (int i = 0; i < 5; i++) {
        double gh1 = (double)ffn.fc1.m_b[i] * inv1mb;
        double gg1 = (double)ffn.gate.m_b[i] * inv1mb;

        // A2. Turunan SiLU vs central difference referensi double (atol=0).
        double h = 1e-4;
        double gn_deriv = (gc_silu_ref(pts[i] + h) - gc_silu_ref(pts[i] - h)) / (2.0 * h);
        gc_check("A2 turunan SiLU (ref double)", i, gh1, gn_deriv, GC_TOL_REF);
        // A3/A4. FD engine (float32) -> pakai atol.
        gc_check("A3 grad cabang pertama (fc1)", i, gh1, fd_branch1[i], GC_TOL_FD, GC_ATOL_FD);
        gc_check("A4 grad cabang gate", i, gg1, fd_gate[i], GC_TOL_FD, GC_ATOL_FD);
    }

    // A5. Gradient gabungan input FFN (bobot acak, d=fd=4).
    FeedForward f2; f2.init(4, 4, rng);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    float x2[4], go2[4];
    for (int i = 0; i < 4; i++) { x2[i] = nd(rng); go2[i] = nd(rng); }
    std::vector<float> hid2(4), out2(4);
    auto loss2 = [&]() -> double {
        f2.forward(x2, out2.data(), hid2);
        double s = 0; for (int i = 0; i < 4; i++) s += (double)go2[i] * out2[i];
        return s;
    };
    double fd_x[4];
    for (int i = 0; i < 4; i++) {
        float orig = x2[i];
        x2[i] = orig + GC_H_FLOAT; double lp = loss2();
        x2[i] = orig - GC_H_FLOAT; double lm = loss2();
        x2[i] = orig;
        fd_x[i] = (lp - lm) / (2.0 * GC_H_FLOAT);
    }
    f2.forward(x2, out2.data(), hid2);
    std::vector<float> gi2(4, 0.0f);
    f2.backward(x2, hid2, go2, gi2.data(), 0.0f);
    for (int i = 0; i < 4; i++)
        gc_check("A5 grad gabungan input FFN", i, (double)gi2[i], fd_x[i], GC_TOL_FD, GC_ATOL_FD);
}

// =========================================================
// B. QK-Norm  (§19.B; lr>0 agar bug "gamma setelah update" teruji)
// =========================================================
static void test_B_qk_norm() {
    printf("\n=== B. QK-Norm (dok §19.B; seq=3, heads=1, dim=4) ===\n");
    std::mt19937 rng(42);
    const int D = 4, SEQ = 3, N = D * SEQ;
    MultiHeadAttention attn; attn.init(D, 1, rng);
    for (int d = 0; d < D; d++) {
        attn.qn_gamma[d] = 0.8f + 0.1f * d;
        attn.kn_gamma[d] = 1.2f - 0.1f * d;
    }
    std::normal_distribution<float> nd(0.0f, 1.0f), ng(0.0f, 0.5f);
    std::vector<float> q0(N), k0(N), dqin(N), dkin(N);
    for (int i = 0; i < N; i++) { q0[i] = nd(rng); k0[i] = nd(rng); dqin[i] = ng(rng); dkin[i] = ng(rng); }

    auto loss_q = [&](int idx, float delta) -> double {
        auto qc = q0; auto kc = k0; qc[idx] += delta;
        attn._qk_norm_fwd(qc, kc, SEQ);
        double s = 0; for (int i = 0; i < N; i++) s += (double)dqin[i]*qc[i] + (double)dkin[i]*kc[i];
        return s;
    };
    auto loss_k = [&](int idx, float delta) -> double {
        auto qc = q0; auto kc = k0; kc[idx] += delta;
        attn._qk_norm_fwd(qc, kc, SEQ);
        double s = 0; for (int i = 0; i < N; i++) s += (double)dqin[i]*qc[i] + (double)dkin[i]*kc[i];
        return s;
    };
    auto loss_gq = [&](int idx, float delta) -> double {
        float orig = attn.qn_gamma[idx]; attn.qn_gamma[idx] = orig + delta;
        auto qc = q0; auto kc = k0; attn._qk_norm_fwd(qc, kc, SEQ);
        attn.qn_gamma[idx] = orig;
        double s = 0; for (int i = 0; i < N; i++) s += (double)dqin[i]*qc[i] + (double)dkin[i]*kc[i];
        return s;
    };
    auto loss_gk = [&](int idx, float delta) -> double {
        float orig = attn.kn_gamma[idx]; attn.kn_gamma[idx] = orig + delta;
        auto qc = q0; auto kc = k0; attn._qk_norm_fwd(qc, kc, SEQ);
        attn.kn_gamma[idx] = orig;
        double s = 0; for (int i = 0; i < N; i++) s += (double)dqin[i]*qc[i] + (double)dkin[i]*kc[i];
        return s;
    };

    std::vector<double> fdq(N), fdk(N), fdgq(D), fdgk(D);
    for (int i = 0; i < N; i++) {
        fdq[i] = (loss_q(i, +GC_H_FLOAT) - loss_q(i, -GC_H_FLOAT)) / (2.0 * GC_H_FLOAT);
        fdk[i] = (loss_k(i, +GC_H_FLOAT) - loss_k(i, -GC_H_FLOAT)) / (2.0 * GC_H_FLOAT);
    }
    for (int d = 0; d < D; d++) {
        fdgq[d] = (loss_gq(d, +1e-2f) - loss_gq(d, -1e-2f)) / (2.0 * 1e-2f);
        fdgk[d] = (loss_gk(d, +1e-2f) - loss_gk(d, -1e-2f)) / (2.0 * 1e-2f);
    }

    std::vector<float> dq = dqin, dk = dkin;
    attn._qk_norm_bwd(q0, k0, dq, dk, SEQ, GC_LR_FIX);
    double inv1mb = 1.0 / (1.0 - (double)ADAM_BETA1);

    for (int i = 0; i < N; i++) {
        gc_check("B1 grad terhadap Query", i, (double)dq[i], fdq[i], GC_TOL_FD, GC_ATOL_FD);
        gc_check("B2 grad terhadap Key",   i, (double)dk[i], fdk[i], GC_TOL_FD, GC_ATOL_FD);
    }
    for (int d = 0; d < D; d++) {
        double gq = (double)attn.m_qn[d] * inv1mb;
        double gk = (double)attn.m_kn[d] * inv1mb;
        gc_check("B3 grad gamma Query (sum_t)", d, gq, fdgq[d], GC_TOL_FD, GC_ATOL_FD);
        gc_check("B4 grad gamma Key (sum_t)",   d, gk, fdgk[d], GC_TOL_FD, GC_ATOL_FD);
    }
    gc_check_bool("B5 satu langkah bias correction",
                  std::fabs((double)attn.b1t_qk - (double)ADAM_BETA1) < 1e-6,
                  (double)attn.b1t_qk, (double)ADAM_BETA1);
}

// =========================================================
// C. RMSNorm  (§19.C; lr>0 agar bug "gamma setelah update" teruji)
// =========================================================
static void test_C_rmsnorm() {
    printf("\n=== C. RMSNorm (dok §19.C; dim=8) ===\n");
    std::mt19937 rng(42);
    const int D = 8;
    RMSNorm rms; rms.init(D);
    for (int i = 0; i < D; i++) rms.gamma[i] = 0.7f + 0.075f * i;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(D), go(D);
    for (int i = 0; i < D; i++) { x[i] = nd(rng); go[i] = nd(rng); }

    // C1. Output forward vs referensi double (murni relatif, atol=0).
    std::vector<float> y(D);
    rms.forward(x.data(), y.data());
    double ms = 0; for (int i = 0; i < D; i++) ms += (double)x[i]*x[i];
    double inv = 1.0 / std::sqrt(ms / D + (double)RMSNORM_EPS);
    for (int i = 0; i < D; i++) {
        double ref = (double)rms.gamma[i] * x[i] * inv;
        gc_check("C1 output forward (ref double)", i, (double)y[i], ref, GC_TOL_REF);
    }

    auto loss_x = [&](int idx, float delta) -> double {
        auto xc = x; xc[idx] += delta;
        std::vector<float> yc(D); rms.forward(xc.data(), yc.data());
        double s = 0; for (int i = 0; i < D; i++) s += (double)go[i]*yc[i];
        return s;
    };
    auto loss_g = [&](int idx, float delta) -> double {
        float orig = rms.gamma[idx]; rms.gamma[idx] = orig + delta;
        std::vector<float> yc(D); rms.forward(x.data(), yc.data());
        rms.gamma[idx] = orig;
        double s = 0; for (int i = 0; i < D; i++) s += (double)go[i]*yc[i];
        return s;
    };
    std::vector<double> fdx(D), fdg(D);
    for (int i = 0; i < D; i++) {
        fdx[i] = (loss_x(i, +GC_H_FLOAT) - loss_x(i, -GC_H_FLOAT)) / (2.0 * GC_H_FLOAT);
        fdg[i] = (loss_g(i, +1e-2f) - loss_g(i, -1e-2f)) / (2.0 * 1e-2f);
    }

    std::vector<float> gi(D, 0.0f);
    rms.backward(x.data(), go.data(), gi.data(), GC_LR_FIX);
    double inv1mb = 1.0 / (1.0 - (double)ADAM_BETA1);
    for (int i = 0; i < D; i++) {
        gc_check("C2 grad input", i, (double)gi[i], fdx[i], GC_TOL_FD, GC_ATOL_FD);
        double gg = (double)rms.m_gamma[i] * inv1mb;
        gc_check("C3 grad gamma", i, gg, fdg[i], GC_TOL_FD, GC_ATOL_FD);
    }
}

// =========================================================
// D. LayerScale  (§19.D)
//    FD parameter skala memakai GC_H_SCALE; kriteria atol (§19 revisi)
//    menutup lantai noise float32 pada gradient per-channel near-zero.
//    Engine tidak diubah (§4.2).
// =========================================================
static void test_D_layerscale() {
    printf("\n=== D. LayerScale (dok §19.D; seq=2, heads=1, dim=FFN_DIM=%d) ===\n", FFN_DIM);
    std::mt19937 rng(42);
    const int D = FFN_DIM, SEQ = 2, N = D * SEQ;
    TransformerBlock blk; blk.init(D, 1, FFN_DIM, rng);
    for (int d = 0; d < D; d++) {
        blk.attn_scale[d] = 0.10f + 0.01f * (d % 7);
        blk.ffn_scale[d]  = 0.15f + 0.01f * (d % 5);
    }
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(N), G(N);
    for (int i = 0; i < N; i++) { x[i] = nd(rng); G[i] = nd(rng); }

    auto blk_loss = [&]() -> double {
        std::vector<float> out(N); std::vector<float> aw;
        blk.forward(x.data(), SEQ, out.data(), aw);
        double s = 0; for (int i = 0; i < N; i++) s += (double)G[i]*out[i];
        return s;
    };

    std::vector<double> fdx(N), fdas(D), fdfs(D);
    for (int i = 0; i < N; i++) {
        float orig = x[i];
        x[i] = orig + GC_H_FLOAT; double lp = blk_loss();
        x[i] = orig - GC_H_FLOAT; double lm = blk_loss();
        x[i] = orig;
        fdx[i] = (lp - lm) / (2.0 * GC_H_FLOAT);
    }
    for (int d = 0; d < D; d++) {
        float orig = blk.attn_scale[d];
        blk.attn_scale[d] = orig + GC_H_SCALE; double lp = blk_loss();
        blk.attn_scale[d] = orig - GC_H_SCALE; double lm = blk_loss();
        blk.attn_scale[d] = orig;
        fdas[d] = (lp - lm) / (2.0 * GC_H_SCALE);

        orig = blk.ffn_scale[d];
        blk.ffn_scale[d] = orig + GC_H_SCALE; lp = blk_loss();
        blk.ffn_scale[d] = orig - GC_H_SCALE; lm = blk_loss();
        blk.ffn_scale[d] = orig;
        fdfs[d] = (lp - lm) / (2.0 * GC_H_SCALE);
    }

    std::vector<float> out(N), aw, gi(N, 0.0f);
    blk.forward(x.data(), SEQ, out.data(), aw);
    blk.backward(x.data(), SEQ, G.data(), aw, gi.data(), 0.0f);
    double inv1mb = 1.0 / (1.0 - (double)ADAM_BETA1);
    for (int d = 0; d < D; d++) {
        double gas = (double)blk.m_as[d] * inv1mb;
        double gfs = (double)blk.m_fs[d] * inv1mb;
        gc_check("D1 grad Attention Scale", d, gas, fdas[d], GC_TOL_FD, GC_ATOL_FD);
        gc_check("D2 grad FFN Scale",       d, gfs, fdfs[d], GC_TOL_FD, GC_ATOL_FD);
    }
    for (int i = 0; i < N; i++)
        gc_check("D3 grad residual input", i, (double)gi[i], fdx[i], GC_TOL_FD, GC_ATOL_FD);
}

// =========================================================
int main() {
    printf("== SPOK v5.0 GRADCHECK (cakupan persis dok §19 A-D + §1.4) ==\n");
    printf("rel_err = |ga-gn| / max(1e-6, |ga|+|gn|); tol ref=%.0e, tol FD=%.0e, atol FD=%.0e\n",
           GC_TOL_REF, GC_TOL_FD, GC_ATOL_FD);
    printf("[PASS*] = lulus via atol (lantai noise float32, §19 revisi); engine tidak diubah (§4.2)\n");
    test_A_silu();
    test_B_qk_norm();
    test_C_rmsnorm();
    test_D_layerscale();
    printf("\n== RINGKASAN: PASS=%d (via atol=%d)  FAIL=%d ==\n", gc_pass, gc_pass_atol, gc_fail);
    printf("%s\n", gc_fail == 0 ? "SEMUA GRADCHECK LULUS -> siap training penuh (§20)."
                                : "ADA GRADCHECK GAGAL -> perbaiki dulu sebelum training.");
    return gc_fail == 0 ? 0 : 1;
}
