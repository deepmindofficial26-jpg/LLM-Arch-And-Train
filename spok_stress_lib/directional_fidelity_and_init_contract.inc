// =============================================================================
//  §F4 — FIDELITAS ARAH & KONTRAK INIT  [STE-3 §6.7 V.fid / V.init]
// =============================================================================

// V.fid: pada lr nyata engine memutasi bobot DI DALAM backward per token.
// Ukuran yang benar = fraksi tanda yang searah, bukan besar error.
struct FidCheck {
    std::string name;
    long moved, agree;
    double fidelity;
    bool auditable, ok;
    FidCheck() : name("-"), moved(0), agree(0), fidelity(0),
                 auditable(false), ok(false) {}
};

static FidCheck fidelity_probe(const Sample& s, int group, float lr) {
    FidCheck R;
    std::vector<ParamRef> inv = param_inventory();
    if (inv.empty() || group < 0 || group >= (int)inv.size()) return R;
    R.name = inv[group].name;
    if (s.prefix_len <= 0 || lr <= 0.0f) return R;
    R.auditable = true;

    std::vector<std::vector<float> > backup(inv.size());
    for (size_t i = 0; i < inv.size(); i++) backup[i] = *inv[i].p;

    std::vector<float> g; std::vector<size_t> off;
    bool got = capture_full_grad(s, g, off);
    for (size_t i = 0; i < inv.size(); i++) *inv[i].p = backup[i];
    if (!got) { R.auditable = false; return R; }

    reset_optimizer();
    train_one(s, lr);

    size_t lo = off[group], hi = off[group + 1];
    const std::vector<float>& after = *inv[group].p;
    for (size_t k = 0; k < after.size() && (lo + k) < hi; k++) {
        double dth = (double)after[k] - (double)backup[group][k];
        if (dth == 0.0) continue;
        R.moved++;
        double gf = (double)g[lo + k];
        if (gf == 0.0) continue;
        // arah turun yang benar: dtheta berlawanan tanda dengan gradien
        if (dth * (-gf) > 0.0) R.agree++;
    }
    for (size_t i = 0; i < inv.size(); i++) *inv[i].p = backup[i];
    reset_optimizer();
    R.fidelity = (R.moved > 0) ? (double)R.agree / (double)R.moved : 1.0;
    R.ok = (R.fidelity >= 0.90);
    return R;
}

// V.init: nilai init vs batas optimizer, per parameter dan per head.
struct InitClipRow {
    std::string name; int index;
    double value, limit; bool over;
    InitClipRow() : index(-1), value(0), limit(0), over(false) {}
};

static void init_clip_limits(const std::string& n, double& lo, double& hi) {
    lo = -WEIGHT_CLIP; hi = WEIGHT_CLIP;
    if (n.find("gamma") != std::string::npos)      { lo = GAMMA_MIN; hi = GAMMA_MAX; }
    else if (n.find("attn_scale") != std::string::npos ||
             n.find("ffn_scale")  != std::string::npos) { lo = 0.01; hi = 5.0; }
    else if (n.find("kit.sink")   != std::string::npos) { lo = -MODERN_SINK_CLAMP; hi = MODERN_SINK_CLAMP; }
    else if (n.find("kit.shift")  != std::string::npos) { lo = -8.0; hi = 8.0; }
    else if (n.find("kit.")       != std::string::npos) { lo = -MODERN_WEIGHT_CLIP; hi = MODERN_WEIGHT_CLIP; }
}

static std::vector<InitClipRow> init_clip_audit() {
    std::vector<InitClipRow> out;
    std::vector<ParamRef> inv = param_inventory();
    for (size_t i = 0; i < inv.size(); i++) {
        double lo, hi; init_clip_limits(inv[i].name, lo, hi);
        const std::vector<float>& p = *inv[i].p;
        for (size_t k = 0; k < p.size(); k++) {
            double v = (double)p[k];
            if (v > hi || v < lo) {
                InitClipRow R; R.name = inv[i].name; R.index = (int)k;
                R.value = v; R.limit = (v > hi) ? hi : lo; R.over = true;
                out.push_back(R);
            }
        }
    }
    return out;
}

// Kontrak init FoX per head: b_f[h] = logit(exp(-2^-(h+1))) vs MODERN_WEIGHT_CLIP.
static std::vector<InitClipRow> forget_init_audit(int heads) {
    std::vector<InitClipRow> out;
    for (int h = 0; h < heads; h++) {
        float sl = 1.0f / std::pow(2.0f, (float)(h + 1));
        double bf = (double)modern::mlogit(std::exp(-sl));
        InitClipRow R; R.name = "kit.forget.b[init]"; R.index = h;
        R.value = bf; R.limit = MODERN_WEIGHT_CLIP;
        R.over = (std::fabs(bf) > MODERN_WEIGHT_CLIP);
        out.push_back(R);
    }
    return out;
}

