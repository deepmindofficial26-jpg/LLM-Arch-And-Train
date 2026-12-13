// =============================================================================
//  11.7  §9 — SELF-TEST GRADIEN (finite difference atas kode produksi)
// =============================================================================
//  Dipanggil sekali di spok_init (native). lr = 0 di seluruh pengujian sehingga
//  tidak ada parameter/momentum yang berubah (invarian I6).
static bool selftest(bool verbose = false) {
    const int d = 8, h = 2, Ls = 5, hd = d / h;
    const float invsd = 1.0f / std::sqrt((float)hd);
    const float EPS = 2e-3f;
    const float TOL = 3e-3f;

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    AttentionKit kit;
    kit.init(d, h, rng);

    // Acak parameter supaya yang diuji adalah kasus UMUM, bukan hanya init.
    for (size_t i = 0; i < kit.forget.w.size(); i++) kit.forget.w[i] = 0.15f * nd(rng);
    for (int i = 0; i < h; i++) kit.forget.b[i] += 0.4f * nd(rng);
    for (size_t i = 0; i < kit.gate.w.size(); i++)   kit.gate.w[i]   = 0.15f * nd(rng);
    for (int i = 0; i < d; i++) kit.gate.b[i] = 0.4f * nd(rng);
    for (int i = 0; i < h; i++) kit.sink[i] = 0.5f * nd(rng);
    for (int i = 0; i < d; i++) kit.shift.th[i] += 0.5f * nd(rng);
    kit.shift.refresh_mu();

    std::vector<float> x((size_t)Ls * d), q((size_t)Ls * d), k((size_t)Ls * d);
    std::vector<float> v((size_t)Ls * d), gao((size_t)Ls * d), ggo((size_t)Ls * d);
    for (size_t i = 0; i < x.size(); i++) {
        x[i] = nd(rng); q[i] = nd(rng); k[i] = nd(rng);
        v[i] = nd(rng); gao[i] = nd(rng); ggo[i] = nd(rng);
    }

    std::vector<float> aw((size_t)h * Ls * Ls, 0.0f);
    std::vector<float> ao((size_t)Ls * d, 0.0f);
    std::vector<float> gated((size_t)Ls * d, 0.0f);

    auto build_ao = [&]() {
        kit.scores(q.data(), k.data(), Ls, invsd, aw.data());
        std::fill(ao.begin(), ao.end(), 0.0f);
        for (int hh = 0; hh < h; hh++)
            for (int i = 0; i < Ls; i++)
                for (int j = 0; j <= i; j++) {
                    float a = aw[(size_t)hh * Ls * Ls + (size_t)i * Ls + j];
                    for (int dd = 0; dd < hd; dd++)
                        ao[(size_t)i * d + hh * hd + dd] += a * v[(size_t)j * d + hh * hd + dd];
                }
    };

    auto lossA = [&]() -> double {           // tanpa gate: uji jalur skor
        build_ao();
        double s = 0.0;
        for (size_t i = 0; i < ao.size(); i++) s += (double)gao[i] * ao[i];
        return s;
    };

    auto lossB = [&]() -> double {           // dengan gate: uji jalur x (M3+M4)
        kit.prepare(x.data(), Ls);
        build_ao();
        kit.gate_apply(ao.data(), gated.data(), Ls);
        double s = 0.0;
        for (size_t i = 0; i < gated.size(); i++) s += (double)ggo[i] * gated[i];
        return s;
    };

    int fails = 0, checks = 0;
    auto cmp = [&](const char* tag, int idx, float ana, float num) {
        checks++;
        float err = std::fabs(ana - num) / (1.0f + std::fabs(ana));
        if (!(err < TOL) || !std::isfinite(ana) || !std::isfinite(num)) {
            fails++;
            if (verbose)
                std::printf("[MSP-1][FAIL] %s[%d] ana=%.6f num=%.6f err=%.6f\n",
                            tag, idx, ana, num, err);
        }
    };

    // ---- T1: dq, dk, dv -----------------------------------------------------
    kit.prepare(x.data(), Ls);
    lossA();
    std::vector<float> dq((size_t)Ls * d, 0.0f), dk((size_t)Ls * d, 0.0f), dv((size_t)Ls * d, 0.0f);
    kit.begin_backward(Ls);
    kit.backward_scores(q.data(), k.data(), v.data(), aw.data(), gao.data(),
                        Ls, invsd, dq.data(), dk.data(), dv.data());

    for (size_t e = 0; e < q.size(); e++) {
        float old = q[e];
        q[e] = old + EPS; double lp = lossA();
        q[e] = old - EPS; double lm = lossA();
        q[e] = old;
        cmp("dq", (int)e, dq[e], (float)((lp - lm) / (2.0 * EPS)));
    }
    for (size_t e = 0; e < k.size(); e++) {
        float old = k[e];
        k[e] = old + EPS; double lp = lossA();
        k[e] = old - EPS; double lm = lossA();
        k[e] = old;
        cmp("dk", (int)e, dk[e], (float)((lp - lm) / (2.0 * EPS)));
    }
    for (size_t e = 0; e < v.size(); e++) {
        float old = v[e];
        v[e] = old + EPS; double lp = lossA();
        v[e] = old - EPS; double lm = lossA();
        v[e] = old;
        cmp("dv", (int)e, dv[e], (float)((lp - lm) / (2.0 * EPS)));
    }

    // ---- T2: dx lewat gate + forget -----------------------------------------
    lossB();                                  // menyiapkan cache & aw terbaru
    std::vector<float> g_ao((size_t)Ls * d, 0.0f);
    std::vector<float> dq2((size_t)Ls * d, 0.0f), dk2((size_t)Ls * d, 0.0f), dv2((size_t)Ls * d, 0.0f);
    std::vector<float> zero((size_t)Ls * d, 0.0f);
    kit.begin_backward(Ls);
    kit.gate_backward(ao.data(), ggo.data(), g_ao.data(), Ls, 0.0f);
    kit.backward_scores(q.data(), k.data(), v.data(), aw.data(), g_ao.data(),
                        Ls, invsd, dq2.data(), dk2.data(), dv2.data());
    kit.finish_decay_sink(Ls, 0.0f);
    kit.shift_backward(zero.data(), Ls, 0.0f);   // q,k,v diperlakukan independen
    const float* gxx = kit.grad();

    for (size_t e = 0; e < x.size(); e++) {
        float old = x[e];
        x[e] = old + EPS; double lp = lossB();
        x[e] = old - EPS; double lm = lossB();
        x[e] = old;
        cmp("dx(gate+forget)", (int)e, gxx[e], (float)((lp - lm) / (2.0 * EPS)));
    }

    // ---- T3: token-shift -----------------------------------------------------
    {
        TokenShift ts; ts.init(d);
        for (int i = 0; i < d; i++) ts.th[i] += 0.6f * nd(rng);
        std::vector<float> y((size_t)Ls * d, 0.0f), gy((size_t)Ls * d), gxT((size_t)Ls * d, 0.0f);
        for (size_t i = 0; i < gy.size(); i++) gy[i] = nd(rng);
        auto lossC = [&]() -> double {
            ts.forward(x.data(), y.data(), Ls);
            double s = 0.0;
            for (size_t i = 0; i < y.size(); i++) s += (double)gy[i] * y[i];
            return s;
        };
        lossC();
        ts.backward(x.data(), gy.data(), gxT.data(), Ls, 0.0f);
        for (size_t e = 0; e < x.size(); e++) {
            float old = x[e];
            x[e] = old + EPS; double lp = lossC();
            x[e] = old - EPS; double lm = lossC();
            x[e] = old;
            cmp("dx(shift)", (int)e, gxT[e], (float)((lp - lm) / (2.0 * EPS)));
        }
    }

    // ---- T4: logit cap + z-loss ----------------------------------------------
    if (LogitGuard::enabled()) {
        const int V = 11;
        std::vector<float> raw((size_t)V), w((size_t)V), dl((size_t)V), z((size_t)V);
        for (int i = 0; i < V; i++) { raw[i] = 3.0f * nd(rng); w[i] = nd(rng); }
        auto lossD = [&]() -> double {
            for (int i = 0; i < V; i++) z[i] = raw[i];
            LogitGuard::forward(z.data(), V);
            double s = 0.0;
            for (int i = 0; i < V; i++) s += (double)w[i] * z[i];
            s += (double)LogitGuard::loss_add(z.data(), V);
            return s;
        };
        lossD();
        for (int i = 0; i < V; i++) dl[i] = w[i];
        LogitGuard::backward_from_raw(raw.data(), dl.data(), V, 1.0f);
        for (int e = 0; e < V; e++) {
            float old = raw[e];
            raw[e] = old + EPS; double lp = lossD();
            raw[e] = old - EPS; double lm = lossD();
            raw[e] = old;
            cmp("dlogit(cap+z)", e, dl[e], (float)((lp - lm) / (2.0 * EPS)));
        }
    }

    if (verbose)
        std::printf("[MSP-1] selftest: %d pemeriksaan, %d gagal → %s\n",
                    checks, fails, (fails == 0) ? "OK" : "GAGAL");
    return fails == 0;
}

