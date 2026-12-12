// =============================================================================
//  [STE-3 §3.4] N = parameter KOMPUTASI INTI (blok + final_ln).
//  Dikecualikan: embed, pos_embed, lm_head, role_head — semuanya penskala
//  vocab/posisi, bukan kapasitas. Pada d=32/V=807 embedding = 59% total,
//  jadi memakai total parameter akan membuat kurva bengkok karena vocab.
//  Dihitung dari ukuran tensor AKTUAL, bukan rumus.
// =============================================================================
static size_t core_param_count() {
    size_t n = 0;
    for (size_t b = 0; b < g_model.blocks.size(); b++) {
        TransformerBlock& B = g_model.blocks[b];
        n += B.ln1.gamma.size() + B.ln2.gamma.size();
        n += B.attn.q_proj.w.size()   + B.attn.q_proj.bias.size();
        n += B.attn.k_proj.w.size()   + B.attn.k_proj.bias.size();
        n += B.attn.v_proj.w.size()   + B.attn.v_proj.bias.size();
        n += B.attn.out_proj.w.size() + B.attn.out_proj.bias.size();
        n += B.attn.qn_gamma.size()   + B.attn.kn_gamma.size();
        n += B.ffn.fc1.w.size()  + B.ffn.fc1.bias.size();
        n += B.ffn.gate.w.size() + B.ffn.gate.bias.size();
        n += B.ffn.fc2.w.size()  + B.ffn.fc2.bias.size();
        n += B.attn_scale.size() + B.ffn_scale.size();
        n += B.attn.kit.param_count();
    }
    n += g_model.final_ln.gamma.size();
    return n;
}

static size_t total_param_count() {
    return core_param_count() + g_model.embed.size() + g_model.pos_embed.size()
         + g_model.lm_head.w.size() + g_model.lm_head.bias.size()
         + g_model.role_head.w.size() + g_model.role_head.bias.size();
}

static double core_param_frac() {
    size_t t = total_param_count();
    return t ? (double)core_param_count() / (double)t : 0.0;
}

// -----------------------------------------------------------------------------
//  Reset seluruh state optimizer (m/v = 0, b1t = b2t = 1).
//  WAJIB sebelum ekstraksi gradien lewat momentum dan sebelum finite-difference.
//  [L2] Kini juga me-reset position embedding (R2).
// -----------------------------------------------------------------------------
static void rst_lin(Linear& L) {
    std::fill(L.m_w.begin(), L.m_w.end(), 0.f);
    std::fill(L.v_w.begin(), L.v_w.end(), 0.f);
    std::fill(L.m_b.begin(), L.m_b.end(), 0.f);
    std::fill(L.v_b.begin(), L.v_b.end(), 0.f);
    L.b1t = 1.f; L.b2t = 1.f;
}
static void rst_rms(RMSNorm& R) {
    std::fill(R.m_gamma.begin(), R.m_gamma.end(), 0.f);
    std::fill(R.v_gamma.begin(), R.v_gamma.end(), 0.f);
    R.b1t = 1.f; R.b2t = 1.f;
}
static void rst_mlin(modern::MLinear& L) {
    std::fill(L.mw.begin(), L.mw.end(), 0.f);
    std::fill(L.vw.begin(), L.vw.end(), 0.f);
    std::fill(L.mb.begin(), L.mb.end(), 0.f);
    std::fill(L.vb.begin(), L.vb.end(), 0.f);
    L.b1t = 1.f; L.b2t = 1.f;
}
static void rst_kit(modern::AttentionKit& k) {
    rst_mlin(k.forget); rst_mlin(k.gate);
    std::fill(k.shift.mth.begin(), k.shift.mth.end(), 0.f);
    std::fill(k.shift.vth.begin(), k.shift.vth.end(), 0.f);
    k.shift.b1t = 1.f; k.shift.b2t = 1.f;
    std::fill(k.msink.begin(), k.msink.end(), 0.f);
    std::fill(k.vsink.begin(), k.vsink.end(), 0.f);
    k.sink_b1t = 1.f; k.sink_b2t = 1.f;
}
static void reset_optimizer() {
    std::fill(g_model.m_embed.begin(), g_model.m_embed.end(), 0.f);
    std::fill(g_model.v_embed.begin(), g_model.v_embed.end(), 0.f);
    g_model.emb_b1t = 1.f; g_model.emb_b2t = 1.f;
    // [L2] Position embedding (R2) — tanpa ini FD & probe P7 tidak bersih.
    std::fill(g_model.m_pos_embed.begin(), g_model.m_pos_embed.end(), 0.f);
    std::fill(g_model.v_pos_embed.begin(), g_model.v_pos_embed.end(), 0.f);
    g_model.pos_emb_b1t = 1.f; g_model.pos_emb_b2t = 1.f;
    for (size_t b = 0; b < g_model.blocks.size(); b++) {
        TransformerBlock& B = g_model.blocks[b];
        rst_rms(B.ln1); rst_rms(B.ln2);
        rst_lin(B.attn.q_proj); rst_lin(B.attn.k_proj);
        rst_lin(B.attn.v_proj); rst_lin(B.attn.out_proj);
        std::fill(B.attn.m_qn.begin(), B.attn.m_qn.end(), 0.f);
        std::fill(B.attn.v_qn.begin(), B.attn.v_qn.end(), 0.f);
        std::fill(B.attn.m_kn.begin(), B.attn.m_kn.end(), 0.f);
        std::fill(B.attn.v_kn.begin(), B.attn.v_kn.end(), 0.f);
        B.attn.b1t_qk = 1.f; B.attn.b2t_qk = 1.f;
        rst_lin(B.ffn.fc1); rst_lin(B.ffn.fc2); rst_lin(B.ffn.gate);
        std::fill(B.m_as.begin(), B.m_as.end(), 0.f);
        std::fill(B.v_as.begin(), B.v_as.end(), 0.f);
        std::fill(B.m_fs.begin(), B.m_fs.end(), 0.f);
        std::fill(B.v_fs.begin(), B.v_fs.end(), 0.f);
        B.b1t_ls = 1.f; B.b2t_ls = 1.f;
        rst_kit(B.attn.kit);
    }
    rst_rms(g_model.final_ln);
    rst_lin(g_model.lm_head); rst_lin(g_model.role_head);
}

static void apply_kit_flags(bool forget, bool sink, bool gate, bool softcap, bool shift) {
    for (size_t b = 0; b < g_model.blocks.size(); b++) {
        modern::AttentionKit& k = g_model.blocks[b].attn.kit;
        k.use_forget = forget; k.use_sink = sink; k.use_gate = gate;
        k.use_softcap = softcap; k.use_shift = shift;
    }
}
static void restore_kit_flags_from_config() {
    apply_kit_flags(MODERN_ENABLE && MODERN_ENABLE_FORGET,
                    MODERN_ENABLE && MODERN_ENABLE_SINK,
                    MODERN_ENABLE && MODERN_ENABLE_HEADGATE,
                    MODERN_ENABLE,
                    MODERN_ENABLE && MODERN_ENABLE_TOKENSHIFT);
}

// Baca folder dataset sembarang (mirror read_dataset_folder, path bebas).
static std::vector<std::vector<std::string> > read_dir_sentences(const std::string& dir) {
    std::vector<std::vector<std::string> > out;
    DIR* d = opendir(dir.c_str());
    if (!d) return out;
    std::vector<std::string> files;
    struct dirent* ent;
    while ((ent = readdir(d)) != NULL) {
        std::string n = ent->d_name;
        if (n.size() > 4 && n[0] != '.' && n.compare(n.size() - 4, 4, ".txt") == 0)
            files.push_back(n);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    std::unordered_set<std::string> seen;
    for (size_t i = 0; i < files.size(); i++) {
        std::ifstream f((dir + "/" + files[i]).c_str());
        if (!f.is_open()) continue;
        std::stringstream ss; ss << f.rdbuf();
        append_sentences(out, ss.str(), seen);
    }
    return out;
}

