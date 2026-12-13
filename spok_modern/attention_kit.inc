// =============================================================================
//  11.5  ATTENTION KIT — pemilik M1, M2, M3, M4, M7
// =============================================================================
//  Seluruh matematika skor dipindahkan ke sini agar:
//   (a) host cukup memanggil 6 fungsi, bukan menyisip rumus di banyak tempat;
//   (b) selftest §9 menguji KODE YANG SAMA dengan yang dipakai training.
//
//  URUTAN PEMAKAIAN (wajib, lihat §4):
//    forward : prepare → scores → gate_apply
//    backward: prepare → gate_apply → begin_backward → gate_backward
//              → backward_scores → finish_decay_sink → shift_backward → grad()
struct AttentionKit {
    // --- konfigurasi runtime (turunan konstanta; layout biner tidak berubah) ---
    int  dim = 0, heads = 0, head_dim = 0;
    bool use_forget = false, use_sink = false, use_gate = false;
    bool use_shift = false, use_softcap = false;

    // --- parameter ---
    MLinear   forget;                 // dim -> heads   (M3)
    MLinear   gate;                   // dim -> dim     (M4)
    TokenShift shift;                 // dim            (M7)
    std::vector<float> sink, msink, vsink, gsink;   // heads (M2)
    float sink_b1t = 1.0f, sink_b2t = 1.0f;
    std::vector<float> slope;         // ALiBi legacy per head (fallback)

    // --- cache (dibangun ulang tiap prepare; tidak pernah dibaca lintas sampel) ---
    int L = 0;
    std::vector<float> xin;           // L*dim   salinan masukan asli
    std::vector<float> xshift;        // L*dim   keluaran token-shift
    std::vector<float> zraw;          // heads*L pre-aktivasi forget (belum clamp)
    std::vector<float> csum;          // heads*L cumsum log f
    std::vector<float> gval;          // L*dim   nilai gate
    std::vector<float> dc;            // heads*L akumulator gradien cumsum
    std::vector<float> dsink;         // heads*L akumulator gradien λ
    std::vector<float> gx;            // L*dim   gradien input total milik kit
    std::vector<float> gz_f;          // L*heads scratch
    std::vector<float> gz_g;          // L*dim   scratch
    std::vector<float> ga;            // L       scratch
    std::vector<float> tmpf, tmpg;    // heads / dim scratch proyeksi

    // [FIX] Accumulate mode (batch training support)
    bool accumulate_mode = false;

    void set_accumulate_mode(bool m) {
        accumulate_mode = m;
        forget.accumulate_mode = m;
        gate.accumulate_mode = m;
        shift.accumulate_mode = m;
    }

    // Apply accumulated gradient to all kit params (batch mode)
    void apply_update(float lr) {
        if (!accumulate_mode || lr <= 0.0f) return;
        forget.apply_update(lr);
        gate.apply_update(lr);
        shift.apply_update(lr);
        if (use_sink) {
            sink_b1t *= ADAM_BETA1; sink_b2t *= ADAM_BETA2;
            float bc1 = std::max(1.0f - sink_b1t, MBC);
            float bc2 = std::max(1.0f - sink_b2t, MBC);
            adam_tensor(sink.data(), msink.data(), vsink.data(), gsink.data(), heads,
                        bc1, bc2, lr, 0.0f, -MODERN_SINK_CLAMP, MODERN_SINK_CLAMP);
        }
        std::fill(gsink.begin(), gsink.end(), 0.0f);
    }

    void reset_accumulator() {
        forget.reset_accumulator();
        gate.reset_accumulator();
        shift.reset_accumulator();
        std::fill(gsink.begin(), gsink.end(), 0.0f);
    }

    // -------------------------------------------------------------------------
    void init(int d, int h, std::mt19937& rng) {
        dim = d; heads = h; head_dim = d / h;

        use_forget  = MODERN_ENABLE && MODERN_ENABLE_FORGET;
        use_sink    = MODERN_ENABLE && MODERN_ENABLE_SINK;
        use_gate    = MODERN_ENABLE && MODERN_ENABLE_HEADGATE;
        use_shift   = MODERN_ENABLE && MODERN_ENABLE_TOKENSHIFT;
        use_softcap = MODERN_ENABLE;

        forget.init(d, h, 0.0f, rng);   // W_f = 0  → decay = ALiBi di init
        gate.init(d, d, 0.0f, rng);     // W_g = 0  → gate = 1 di init
        shift.init(d);

        slope.assign((size_t)h, 0.0f);
        for (int hh = 0; hh < h; hh++) {
            float sl = 1.0f / std::pow(2.0f, (float)(hh + 1));   // selaras v5.0
            slope[hh] = sl;
            // b_f = logit(exp(-slope)) ⇒ log f = -slope ⇒ D_ij = slope*(j-i)
            forget.b[hh] = mlogit(std::exp(-sl));
        }

        sink.assign((size_t)h, MODERN_SINK_INIT);
        msink.assign((size_t)h, 0.0f);
        vsink.assign((size_t)h, 0.0f);
        gsink.assign((size_t)h, 0.0f);
        sink_b1t = 1.0f; sink_b2t = 1.0f;

        tmpf.assign((size_t)h, 0.0f);
        tmpg.assign((size_t)d, 0.0f);
    }

    // -------------------------------------------------------------------------
    //  prepare: bangun cache & kembalikan pointer input untuk proyeksi Q/K/V.
    //  Pointer yang dikembalikan valid sampai prepare() berikutnya.
    // -------------------------------------------------------------------------
    const float* prepare(const float* x, int seq) {
        L = seq;
        xin.assign(x, x + (size_t)seq * dim);

        zraw.assign((size_t)heads * seq, 0.0f);
        csum.assign((size_t)heads * seq, 0.0f);

        if (use_forget) {
            for (int t = 0; t < seq; t++) {
                forget.forward(&xin[(size_t)t * dim], tmpf.data());
                for (int h = 0; h < heads; h++) {
                    float z = tmpf[h];
                    zraw[(size_t)h * seq + t] = z;
                    float zc = mclamp(z, -MODERN_FORGET_Z_CLAMP, MODERN_FORGET_Z_CLAMP);
                    float lf = mlogsig(zc);
                    float prev = (t > 0) ? csum[(size_t)h * seq + t - 1] : 0.0f;
                    csum[(size_t)h * seq + t] = prev + lf;
                }
            }
        }

        gval.assign((size_t)seq * dim, 1.0f);
        if (use_gate) {
            for (int t = 0; t < seq; t++) {
                gate.forward(&xin[(size_t)t * dim], tmpg.data());
                for (int d = 0; d < dim; d++)
                    gval[(size_t)t * dim + d] = MODERN_GATE_SCALE * msigmoid(tmpg[d]);
            }
        }

        if (use_shift) {
            xshift.assign((size_t)seq * dim, 0.0f);
            shift.forward(xin.data(), xshift.data(), seq);
            return xshift.data();
        }
        return xin.data();
    }

    // -------------------------------------------------------------------------
    //  scores: raw → soft-cap → bias decay → softmax(+sink).
    //  aw layout: [h][i][j] dengan ukuran heads*seq*seq, j>i diisi 0.
    //  Output aw = PROBABILITAS (sama seperti kontrak v5.0).
    // -------------------------------------------------------------------------
    void scores(const float* q, const float* k, int seq, float invsd, float* aw) const {
        const int hd = head_dim, td = dim, nh = heads;
        const float CAP = MODERN_ATTN_LOGIT_CAP;

        for (int h = 0; h < nh; h++) {
            const size_t base = (size_t)h * seq * seq;
            const float sl = use_sink ? sink[h] : 0.0f;

            for (int i = 0; i < seq; i++) {
                float* row = &aw[base + (size_t)i * seq];
                for (int j = i + 1; j < seq; j++) row[j] = 0.0f;

                const float ci = use_forget ? csum[(size_t)h * seq + i] : 0.0f;
                const float* qi = &q[(size_t)i * td + h * hd];
                float mx = use_sink ? sl : -1e9f;

                for (int j = 0; j <= i; j++) {
                    const float* kj = &k[(size_t)j * td + h * hd];
                    float raw = 0.0f;
                    for (int d = 0; d < hd; d++) raw += qi[d] * kj[d];
                    raw *= invsd;

                    float cr = use_softcap ? msoftcap(raw, CAP) : raw;

                    float bias;
                    if (use_forget) {
                        if (j < MODERN_SINK_TOKENS) bias = 0.0f;
                        else {
                            float df = ci - csum[(size_t)h * seq + j];
                            bias = (df < -MODERN_DECAY_MAX) ? -MODERN_DECAY_MAX : df;
                        }
                    } else {
                        bias = (j < MODERN_SINK_TOKENS) ? 0.0f
                                                        : slope[h] * (float)(j - i);
                    }

                    float s = cr + bias;
                    // Mode legacy: pertahankan pengaman lama persis seperti v5.0.
                    // Mode modern: rentang sudah dijamin I1, clamp tidak diperlukan.
                    if (!use_softcap) s = mclamp(s, -60.0f, 60.0f);

                    row[j] = s;
                    if (s > mx) mx = s;
                }

                // I2: suku maksimum menyumbang exp(0)=1 ⇒ sum >= 1.
                float sum = use_sink ? std::exp(sl - mx) : 0.0f;
                for (int j = 0; j <= i; j++) {
                    float e = std::exp(row[j] - mx);
                    row[j] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                for (int j = 0; j <= i; j++) row[j] *= inv;
            }
        }
    }

    // -------------------------------------------------------------------------
    void gate_apply(const float* ao, float* gated, int seq) const {
        const size_t n = (size_t)seq * dim;
        if (!use_gate) { for (size_t i = 0; i < n; i++) gated[i] = ao[i]; return; }
        for (size_t i = 0; i < n; i++) gated[i] = ao[i] * gval[i];
    }

    // -------------------------------------------------------------------------
    void begin_backward(int seq) {
        dc.assign((size_t)heads * seq, 0.0f);
        dsink.assign((size_t)heads * seq, 0.0f);
        gx.assign((size_t)seq * dim, 0.0f);
    }

    // -------------------------------------------------------------------------
    //  M4 backward. g_ao DITULIS (bukan akumulatif); gx kit diakumulasi.
    // -------------------------------------------------------------------------
    void gate_backward(const float* ao, const float* g_gated, float* g_ao,
                       int seq, float lr) {
        const size_t n = (size_t)seq * dim;
        for (size_t i = 0; i < n; i++) g_ao[i] = g_gated[i] * gval[i];
        if (!use_gate) return;

        gz_g.assign(n, 0.0f);
        for (size_t i = 0; i < n; i++) {
            float g = gval[i];
            float gg = g_gated[i] * ao[i];
            // dg/dz = g * (1 - g/GSCALE)
            gz_g[i] = gg * g * (1.0f - g / MODERN_GATE_SCALE);
        }
        for (int t = 0; t < seq; t++)
            gate.backward(&xin[(size_t)t * dim], &gz_g[(size_t)t * dim],
                          &gx[(size_t)t * dim], lr);
    }

    // -------------------------------------------------------------------------
    //  M1+M2+M3 backward pada level skor.
    //  dq, dk, dv bersifat AKUMULATIF dan harus dinolkan caller.
    //  dc & dsink diisi untuk dipakai finish_decay_sink().
    // -------------------------------------------------------------------------
    void backward_scores(const float* q, const float* k, const float* v,
                         const float* aw, const float* gao, int seq, float invsd,
                         float* dq, float* dk, float* dv)
    {
        const int hd = head_dim, td = dim, nh = heads;
        const float CAP = MODERN_ATTN_LOGIT_CAP;
        ga.assign((size_t)seq, 0.0f);

        for (int h = 0; h < nh; h++) {
            const size_t base = (size_t)h * seq * seq;

            for (int i = 0; i < seq; i++) {
                const float* row = &aw[base + (size_t)i * seq];
                const float* g_i = &gao[(size_t)i * td + h * hd];

                // (1) g_ij, T_i, dan gradien value
                float term = 0.0f, psum = 0.0f;
                for (int j = 0; j <= i; j++) {
                    const float* vj = &v[(size_t)j * td + h * hd];
                    float dot = 0.0f;
                    for (int d = 0; d < hd; d++) dot += g_i[d] * vj[d];
                    ga[j] = dot;
                    float a = row[j];
                    term += a * dot;
                    psum += a;
                    float* dvj = &dv[(size_t)j * td + h * hd];
                    for (int d = 0; d < hd; d++) dvj[d] += a * g_i[d];
                }

                // (2) M2: gradien logit sink (gradien hulu a_sink = 0)
                if (use_sink) {
                    float asink = mclamp(1.0f - psum, 0.0f, 1.0f);
                    dsink[(size_t)h * seq + i] = -asink * term;
                }

                // (3) softmax backward + soft-cap + rute ke decay
                const float ci = use_forget ? csum[(size_t)h * seq + i] : 0.0f;
                const float* qi = &q[(size_t)i * td + h * hd];
                float* dqi = &dq[(size_t)i * td + h * hd];

                for (int j = 0; j <= i; j++) {
                    const float a = row[j];
                    const float ds = a * (ga[j] - term);
                    if (ds == 0.0f) continue;

                    const float* kj = &k[(size_t)j * td + h * hd];
                    float raw = 0.0f;
                    for (int d = 0; d < hd; d++) raw += qi[d] * kj[d];
                    raw *= invsd;

                    float capd = 1.0f, cr = raw;
                    if (use_softcap) {
                        float t = std::tanh(raw / CAP);
                        capd = 1.0f - t * t;
                        cr = CAP * t;
                    }

                    float bias;
                    bool decay_active = false;
                    if (use_forget) {
                        if (j < MODERN_SINK_TOKENS) bias = 0.0f;
                        else {
                            float df = ci - csum[(size_t)h * seq + j];
                            if (df > -MODERN_DECAY_MAX) { bias = df; decay_active = true; }
                            else bias = -MODERN_DECAY_MAX;   // subgradien 0
                        }
                    } else {
                        bias = (j < MODERN_SINK_TOKENS) ? 0.0f
                                                        : slope[h] * (float)(j - i);
                    }

                    if (!use_softcap) {
                        float s = cr + bias;
                        if (s < -60.0f || s > 60.0f) continue;  // turunan clamp = 0
                    }

                    const float dsc = ds * capd * invsd;
                    float* dkj = &dk[(size_t)j * td + h * hd];
                    for (int d = 0; d < hd; d++) {
                        dqi[d] += dsc * kj[d];
                        dkj[d] += dsc * qi[d];
                    }

                    if (use_forget && decay_active) {
                        dc[(size_t)h * seq + i] += ds;
                        dc[(size_t)h * seq + j] -= ds;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    //  M3 (reverse-cumsum → proyeksi forget) + M2 (update λ).
    // -------------------------------------------------------------------------
    void finish_decay_sink(int seq, float lr) {
        if (use_forget) {
            gz_f.assign((size_t)seq * heads, 0.0f);
            for (int h = 0; h < heads; h++) {
                float acc = 0.0f;
                for (int t = seq - 1; t >= 0; t--) {
                    acc += dc[(size_t)h * seq + t];      // reverse cumsum
                    float z = zraw[(size_t)h * seq + t];
                    if (z < -MODERN_FORGET_Z_CLAMP || z > MODERN_FORGET_Z_CLAMP)
                        continue;                        // turunan clamp = 0
                    float f = msigmoid(z);
                    gz_f[(size_t)t * heads + h] = acc * (1.0f - f);
                }
            }
            for (int t = 0; t < seq; t++)
                forget.backward(&xin[(size_t)t * dim], &gz_f[(size_t)t * heads],
                                &gx[(size_t)t * dim], lr);
        }

        if (use_sink) {
            if (!accumulate_mode) std::fill(gsink.begin(), gsink.end(), 0.0f);
            for (int h = 0; h < heads; h++) {
                float s = 0.0f;
                for (int t = 0; t < seq; t++) s += dsink[(size_t)h * seq + t];
                gsink[h] += s;                       // AKUMULASI
            }
            if (!accumulate_mode) {
                if (lr > 0.0f) {
                    sink_b1t *= ADAM_BETA1; sink_b2t *= ADAM_BETA2;
                    float bc1 = std::max(1.0f - sink_b1t, MBC);
                    float bc2 = std::max(1.0f - sink_b2t, MBC);
                    adam_tensor(sink.data(), msink.data(), vsink.data(), gsink.data(), heads,
                                bc1, bc2, lr, 0.0f, -MODERN_SINK_CLAMP, MODERN_SINK_CLAMP);
                }
                std::fill(gsink.begin(), gsink.end(), 0.0f);
            }
        }
    }

    // -------------------------------------------------------------------------
    //  M7: kembalikan gradien dari domain ter-shift ke domain x asli, lalu
    //  tambahkan ke gx kit. Bila shift mati, ini penjumlahan lurus.
    // -------------------------------------------------------------------------
    void shift_backward(const float* gy, int seq, float lr) {
        const size_t n = (size_t)seq * dim;
        if (!use_shift) {
            for (size_t i = 0; i < n; i++) gx[i] += gy[i];
            return;
        }
        shift.backward(xin.data(), gy, gx.data(), seq, lr);
    }

    const float* grad() const { return gx.data(); }

    // -------------------------------------------------------------------------
    //  Serialisasi (urutan FIXED, lihat §6)
    // -------------------------------------------------------------------------
    size_t param_count() const {
        return forget.w.size() + forget.b.size()
             + gate.w.size()   + gate.b.size()
             + sink.size() + shift.th.size();
    }

    void export_params(std::vector<float>& out) const {
        out.insert(out.end(), forget.w.begin(), forget.w.end());
        out.insert(out.end(), forget.b.begin(), forget.b.end());
        out.insert(out.end(), gate.w.begin(),   gate.w.end());
        out.insert(out.end(), gate.b.begin(),   gate.b.end());
        out.insert(out.end(), sink.begin(),     sink.end());
        out.insert(out.end(), shift.th.begin(), shift.th.end());
    }

    bool import_params(const float*& p, const float* e) {
        if ((size_t)(e - p) < param_count()) return false;
        auto pull = [&](std::vector<float>& v) {
            for (size_t i = 0; i < v.size(); i++) v[i] = *p++;
        };
        pull(forget.w); pull(forget.b);
        pull(gate.w);   pull(gate.b);
        pull(sink);     pull(shift.th);
        shift.refresh_mu();
        return healthy();
    }

    bool healthy() const {
        if (!forget.healthy()) return false;
        if (!gate.healthy())   return false;
        if (!shift.healthy())  return false;
        if (!mfinite_vec(sink) || !mfinite_vec(msink) || !mfinite_vec(vsink)) return false;
        return true;
    }
};

