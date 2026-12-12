// =============================================================================
//  §F2 — INSTRUMEN DETEKSI GENERIK
// -----------------------------------------------------------------------------
//  Tidak satu pun fungsi di bawah mengetahui bug apa yang dicari. Mereka
//  menegakkan sifat yang wajib berlaku untuk implementasi apa pun yang benar,
//  lalu melaporkan pelanggaran beserta NAMA tensor / posisi / kondisi.
//  Pola pelanggaran itulah yang mendiagnosis, bukan daftar hipotesis.
//
//  BATAS JUJUR (ditemukan dari kode engine, bukan asumsi):
//    Linear/RMSNorm/kit.backward dipanggil PER TOKEN, sehingga momentum
//    berisi jumlah terdiskon beta1: m = (1-b1) * sum b1^(L-t) g_t.
//    Ekstraksi g = m/(1-b1) karena itu HANYA eksak bila grup disentuh sekali:
//      - embed / pos_embed : sekali per id / posisi  -> eksak
//      - grup bobot lain   : eksak hanya bila L == 1
//    Instrumen menandai sendiri lewat flag `auditable`, bukan gagal-palsu.
// =============================================================================

// ---- L11: inventaris SELURUH tensor ----------------------------------------
struct ParamRef {
    std::string name;
    std::vector<float>* p;   // parameter
    std::vector<float>* m;   // momentum pasangannya
    int kind;                // 0 = matriks bobot, 1 = bias/gamma/scale, 2 = kit
};

static std::vector<ParamRef> param_inventory() {
    std::vector<ParamRef> V;
    auto add = [&](const std::string& n, std::vector<float>& p,
                   std::vector<float>* m, int k) {
        ParamRef r; r.name = n; r.p = &p; r.m = m; r.kind = k;
        V.push_back(r);
    };
    add("embed",     g_model.embed,     &g_model.m_embed,     0);
    add("pos_embed", g_model.pos_embed, &g_model.m_pos_embed, 0);
    for (size_t b = 0; b < g_model.blocks.size(); b++) {
        TransformerBlock& B = g_model.blocks[b];
        std::string q = "b" + std::to_string((long long)b) + ".";
        add(q + "ln1.gamma",  B.ln1.gamma,        &B.ln1.m_gamma,        1);
        add(q + "ln2.gamma",  B.ln2.gamma,        &B.ln2.m_gamma,        1);
        add(q + "q.w",        B.attn.q_proj.w,    &B.attn.q_proj.m_w,    0);
        add(q + "q.b",        B.attn.q_proj.bias, &B.attn.q_proj.m_b,    1);
        add(q + "k.w",        B.attn.k_proj.w,    &B.attn.k_proj.m_w,    0);
        add(q + "k.b",        B.attn.k_proj.bias, &B.attn.k_proj.m_b,    1);
        add(q + "v.w",        B.attn.v_proj.w,    &B.attn.v_proj.m_w,    0);
        add(q + "v.b",        B.attn.v_proj.bias, &B.attn.v_proj.m_b,    1);
        add(q + "out.w",      B.attn.out_proj.w,  &B.attn.out_proj.m_w,  0);
        add(q + "out.b",      B.attn.out_proj.bias,&B.attn.out_proj.m_b, 1);
        add(q + "qn.gamma",   B.attn.qn_gamma,    &B.attn.m_qn,          1);
        add(q + "kn.gamma",   B.attn.kn_gamma,    &B.attn.m_kn,          1);
        add(q + "fc1.w",      B.ffn.fc1.w,        &B.ffn.fc1.m_w,        0);
        add(q + "fc1.b",      B.ffn.fc1.bias,     &B.ffn.fc1.m_b,        1);
        add(q + "gate.w",     B.ffn.gate.w,       &B.ffn.gate.m_w,       0);
        add(q + "gate.b",     B.ffn.gate.bias,    &B.ffn.gate.m_b,       1);
        add(q + "fc2.w",      B.ffn.fc2.w,        &B.ffn.fc2.m_w,        0);
        add(q + "fc2.b",      B.ffn.fc2.bias,     &B.ffn.fc2.m_b,        1);
        add(q + "attn_scale", B.attn_scale,       &B.m_as,               1);
        add(q + "ffn_scale",  B.ffn_scale,        &B.m_fs,               1);
        add(q + "kit.forget.w", B.attn.kit.forget.w, &B.attn.kit.forget.mw, 2);
        add(q + "kit.forget.b", B.attn.kit.forget.b, &B.attn.kit.forget.mb, 2);
        add(q + "kit.gate.w",   B.attn.kit.gate.w,   &B.attn.kit.gate.mw,   2);
        add(q + "kit.gate.b",   B.attn.kit.gate.b,   &B.attn.kit.gate.mb,   2);
        add(q + "kit.sink",     B.attn.kit.sink,     &B.attn.kit.msink,     2);
        add(q + "kit.shift.th", B.attn.kit.shift.th, &B.attn.kit.shift.mth, 2);
    }
    add("final_ln.gamma", g_model.final_ln.gamma, &g_model.final_ln.m_gamma, 1);
    add("lm_head.w",      g_model.lm_head.w,      &g_model.lm_head.m_w,      0);
    add("lm_head.b",      g_model.lm_head.bias,   &g_model.lm_head.m_b,      1);
    add("role_head.w",    g_model.role_head.w,    &g_model.role_head.m_w,    0);
    add("role_head.b",    g_model.role_head.bias, &g_model.role_head.m_b,    1);
    return V;
}

// ---- L12: tangkap gradien seluruh parameter --------------------------------
//  lr = 1e-12, BUKAN 0: modern::adam_tensor return lebih awal bila lr <= 0,
//  sehingga momentum kit tidak terisi dan kit tidak bisa diaudit sama sekali.
//  Pada 1e-12 bobot bergeser ~1e-12, jauh di bawah eps finite-difference.
static const float GRAD_PROBE_LR = 1e-12f;

static bool capture_full_grad(const Sample& s, std::vector<float>& gflat,
                              std::vector<size_t>& off) {
    gflat.clear(); off.clear();
    reset_optimizer();
    train_one(s, GRAD_PROBE_LR);
    std::vector<ParamRef> inv = param_inventory();
    const float omb = 1.0f - ADAM_BETA1;
    for (size_t i = 0; i < inv.size(); i++) {
        off.push_back(gflat.size());
        size_t n = inv[i].p->size();
        if (!inv[i].m || inv[i].m->size() != n) {
            for (size_t k = 0; k < n; k++) gflat.push_back(0.f);
            continue;
        }
        const std::vector<float>& m = *inv[i].m;
        for (size_t k = 0; k < n; k++) gflat.push_back(m[k] / omb);
    }
    off.push_back(gflat.size());
    return !gflat.empty();
}

static bool grad_exact_for(const std::string& name, int L) {
    // Grup yang di-update SEKALI per backward -> eksak pada SEMBARANG L:
    //   embed / pos_embed  : sekali per id / posisi
    //   qn.gamma/kn.gamma  : _qk_norm_bwd akumulasi lalu satu update
    //   attn_scale/ffn_scale : LayerScale satu update per blok
    //   kit.sink           : finish_decay_sink satu adam_tensor
    //   kit.shift.th       : TokenShift::backward satu adam_tensor
    // Grup lain (Linear/RMSNorm/MLinear dipanggil PER TOKEN) -> hanya L==1,
    // karena momentumnya berisi jumlah terdiskon beta1.
    if (name == "embed" || name == "pos_embed") return true;
    if (name.find("qn.gamma")   != std::string::npos) return true;
    if (name.find("kn.gamma")   != std::string::npos) return true;
    if (name.find("attn_scale") != std::string::npos) return true;
    if (name.find("ffn_scale")  != std::string::npos) return true;
    if (name.find("kit.sink")   != std::string::npos) return true;
    if (name.find("kit.shift")  != std::string::npos) return true;
    return L <= 1;
}

// ---- L13: audit arah — menutup SELURUH ruang parameter ---------------------
//  Membandingkan <g,u> dengan (L(+eps u) - L(-eps u)) / 2eps pada satu grup.
//  Per-grup (bukan global) supaya terlokalisasi DAN terkondisi numerik:
//  <g,u> ~ ||g_grup||/sqrt(n_grup), lebih besar dari noise float32.
struct DirCheck {
    std::string name;
    double dot_pred, fd_meas, rel;
    bool auditable, ok;
    DirCheck() : name("-"), dot_pred(0), fd_meas(0), rel(0),
                 auditable(false), ok(false) {}
};

static DirCheck directional_probe(const Sample& s, unsigned seed, int group,
                                  double eps = FD_EPS_EMBED) {
    DirCheck R;
    std::vector<ParamRef> inv = param_inventory();
    if (inv.empty() || group < 0 || group >= (int)inv.size()) return R;
    R.name = inv[group].name;
    if (!grad_exact_for(R.name, s.prefix_len)) return R;
    if (R.name == "pos_embed" && s.prefix_len > MAXLEN) return R;
    if (R.name == "embed") {
        std::unordered_set<int> seen;
        for (int t = 0; t < s.prefix_len; t++)
            if (!seen.insert(g_model.safe_id(s.ids[t])).second) return R;
    }
    R.auditable = true;

    // simpan SEBELUM capture, agar FD berpusat di titik gradien dihitung
    std::vector<std::vector<float> > backup(inv.size());
    for (size_t i = 0; i < inv.size(); i++) backup[i] = *inv[i].p;

    std::vector<float> g; std::vector<size_t> off;
    bool got = capture_full_grad(s, g, off);
    for (size_t i = 0; i < inv.size(); i++) *inv[i].p = backup[i];
    if (!got) { R.auditable = false; return R; }

    size_t lo = off[group], hi = off[group + 1];
    if (hi <= lo) { R.auditable = false; return R; }

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> u(hi - lo);
    double un = 0;
    for (size_t i = 0; i < u.size(); i++) { u[i] = nd(rng); un += (double)u[i]*u[i]; }
    un = std::sqrt(std::max(1e-30, un));
    for (size_t i = 0; i < u.size(); i++) u[i] = (float)(u[i] / un);

    double dot = 0;
    for (size_t i = 0; i < u.size(); i++) dot += (double)g[lo + i] * u[i];

    std::vector<float>& p = *inv[group].p;
    double lp = 0, lm = 0;
    for (int pass = 0; pass < 2; pass++) {
        double sg = pass ? -1.0 : 1.0;
        for (size_t k = 0; k < p.size(); k++)
            p[k] = (float)(backup[group][k] + sg * eps * u[k]);
        double v = probe_objective(s);
        if (pass == 0) lp = v; else lm = v;
        for (size_t k = 0; k < p.size(); k++) p[k] = backup[group][k];
    }

    R.dot_pred = dot;
    R.fd_meas  = (lp - lm) / (2.0 * eps);
    R.rel = std::fabs(R.dot_pred - R.fd_meas) / (1.0 + std::fabs(R.dot_pred));
    R.ok  = std::isfinite(R.rel) && (R.rel < FD_TOL);
    return R;
}

// ---- L14: partisipasi — detektor parameter yatim ---------------------------
//  Setiap tensor wajib bergerak saat dilatih. Yang diam sementara yang lain
//  bergerak = rute gradien putus. Nama tensor muncul sendiri.
struct ParamMove {
    std::string name;
    size_t n;
    double rel_move;
    long changed;
    bool at_clip;
    ParamMove() : n(0), rel_move(0), changed(0), at_clip(false) {}
};

static std::vector<ParamMove> participation_probe(const Sample& s, int steps, float lr) {
    std::vector<ParamRef> inv = param_inventory();
    std::vector<std::vector<float> > p0(inv.size());
    for (size_t i = 0; i < inv.size(); i++) p0[i] = *inv[i].p;
    reset_optimizer();
    for (int k = 0; k < steps; k++) train_one(s, lr);
    std::vector<ParamMove> out;
    for (size_t i = 0; i < inv.size(); i++) {
        const std::vector<float>& a = p0[i];
        const std::vector<float>& b = *inv[i].p;
        ParamMove M; M.name = inv[i].name; M.n = b.size();
        double dn = 0, wn = 0; long ch = 0; bool clip = false;
        for (size_t k = 0; k < b.size() && k < a.size(); k++) {
            double d = (double)b[k] - a[k];
            dn += d * d; wn += (double)a[k] * a[k];
            if (b[k] != a[k]) ch++;
            if (std::fabs((double)b[k]) >= WEIGHT_CLIP - 1e-4) clip = true;
        }
        M.rel_move = (wn > 1e-20) ? std::sqrt(dn) / std::sqrt(wn) : std::sqrt(dn);
        M.changed = ch; M.at_clip = clip;
        out.push_back(M);
    }
    for (size_t i = 0; i < inv.size(); i++) *inv[i].p = p0[i];
    reset_optimizer();
    return out;
}

// ---- L15: relasi metamorfik ------------------------------------------------
static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    double m = 0;
    for (size_t i = 0; i < a.size(); i++) {
        double d = std::fabs((double)a[i] - (double)b[i]);
        if (std::isfinite(d)) m = std::max(m, d);
    }
    return m;
}

// (a) input sama -> output identik bit, berapa kali pun dipanggil
static double repeat_purity(const Sample& s, int reps) {
    int L = s.prefix_len, V = g_model.vocab_size;
    if (L <= 0 || V <= 0 || reps < 2) return 0.0;
    std::vector<float> a((size_t)L * V), b((size_t)L * V);
    std::vector<std::vector<float> > aw;
    g_model.forward(s.ids, L, a.data(), aw);
    double worst = 0.0;
    for (int r = 1; r < reps; r++) {
        g_model.forward(s.ids, L, b.data(), aw);
        worst = std::max(worst, max_abs_diff(a, b));
    }
    return worst;
}

// (b) A, B, A -> A pertama harus identik dengan A ketiga
static double cross_sample_purity(const Sample& sa, const Sample& sb) {
    int La = sa.prefix_len, Lb = sb.prefix_len, V = g_model.vocab_size;
    if (La <= 0 || Lb <= 0 || V <= 0) return 0.0;
    std::vector<float> a1((size_t)La * V), a2((size_t)La * V), bb((size_t)Lb * V);
    std::vector<std::vector<float> > aw;
    g_model.forward(sa.ids, La, a1.data(), aw);
    g_model.forward(sb.ids, Lb, bb.data(), aw);
    g_model.forward(sa.ids, La, a2.data(), aw);
    return max_abs_diff(a1, a2);
}

// (c) kausalitas: logit posisi t tidak boleh berubah bila ekor dipotong
static double prefix_consistency(const Sample& s) {
    int L = s.prefix_len, V = g_model.vocab_size;
    if (L < 2 || V <= 0) return 0.0;
    std::vector<float> full((size_t)L * V);
    std::vector<std::vector<float> > aw;
    g_model.forward(s.ids, L, full.data(), aw);
    double worst = 0.0;
    for (int cut = 1; cut < L; cut++) {
        std::vector<float> part((size_t)cut * V);
        g_model.forward(s.ids, cut, part.data(), aw);
        for (int t = 0; t < cut; t++)
            for (int v = 0; v < V; v++) {
                double d = std::fabs((double)full[(size_t)t * V + v]
                                   - (double)part[(size_t)t * V + v]);
                if (std::isfinite(d)) worst = std::max(worst, d);
            }
    }
    return worst;
}

// (d) isi di luar prefix tidak boleh berpengaruh
static double tail_independence(const Sample& s, unsigned seed) {
    int L = s.prefix_len, V = g_model.vocab_size;
    if (L <= 0 || V <= 0 || L >= MAXLEN) return 0.0;
    Sample t = s;
    std::mt19937 rng(seed);
    for (int i = L; i < MAXLEN; i++)
        t.ids[i] = (int)(rng() % (unsigned)std::max(1, V));
    std::vector<float> a((size_t)L * V), b((size_t)L * V);
    std::vector<std::vector<float> > aw;
    g_model.forward(s.ids, L, a.data(), aw);
    g_model.forward(t.ids, L, b.data(), aw);
    return max_abs_diff(a, b);
}

// (e) sumbu kondisi: skala seluruh bobot, lalu pulihkan
static std::vector<std::vector<float> > scale_all_params(double c) {
    std::vector<ParamRef> inv = param_inventory();
    std::vector<std::vector<float> > backup(inv.size());
    for (size_t i = 0; i < inv.size(); i++) {
        backup[i] = *inv[i].p;
        std::vector<float>& p = *inv[i].p;
        for (size_t k = 0; k < p.size(); k++) p[k] = (float)(c * p[k]);
    }
    return backup;
}

static void restore_all_params(const std::vector<std::vector<float> >& backup) {
    std::vector<ParamRef> inv = param_inventory();
    for (size_t i = 0; i < inv.size() && i < backup.size(); i++) *inv[i].p = backup[i];
}
