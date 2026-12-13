// =========================================================
// Serialization (guarded)
// =========================================================
static bool rd_u32(const uint8_t*& p, const uint8_t* e, uint32_t& v) { if (p + 4 > e) return false; memcpy(&v, p, 4); p += 4; return true; }
static bool rd_fl(const uint8_t*& p, const uint8_t* e, float* d, size_t n) { if (!d && n) return false; size_t b = n * sizeof(float); if (p + b > e) return false; memcpy(d, p, b); p += b; return true; }

static bool rd_kit(const uint8_t*& p, const uint8_t* e, modern::AttentionKit& kit) {
    size_t n = kit.param_count();
    size_t b = n * sizeof(float);
    if ((size_t)(e - p) < b) return false;
    std::vector<float> tmp(n);
    if (n) memcpy(tmp.data(), p, b);
    p += b;
    const float* fp = tmp.data();
    const float* fe = fp + n;
    return kit.import_params(fp, fe);
}

static bool fw_kit(FILE* f, const modern::AttentionKit& kit) {
    std::vector<float> tmp;
    tmp.reserve(kit.param_count());
    kit.export_params(tmp);
    if (tmp.empty()) return true;
    return fwrite(tmp.data(), 4, tmp.size(), f) == tmp.size();
}

static bool load_core(const uint8_t* buf, size_t len) {
    SPOK_REQUIRE_RET(buf != nullptr && len >= 32, "load_core", "buf null/len kecil", false);
    const uint8_t* p = buf; const uint8_t* e = buf + len;
    uint32_t magic, ver, vs, dm, nb, vh, mtag;
    if (!rd_u32(p, e, magic) || magic != BIN_MAGIC) return false;
    if (!rd_u32(p, e, ver) || ver != BIN_VERSION_EFFECTIVE) return false;
    if (!rd_u32(p, e, vs) || !rd_u32(p, e, dm) || !rd_u32(p, e, nb)) return false;
    if ((int)dm != DIM || (int)nb != N_BLOCKS) return false;
    if ((int)vs <= 0 || (int)vs > 2000000) return false;      // sanity (BPE: 4096, word: up to 2M)
    if (!rd_u32(p, e, vh) || vh != g_tokenizer.hash()) return false;
    if (!rd_u32(p, e, mtag) || mtag != MODERN_BIN_TAG) return false;

    std::mt19937 rng(42);
    g_model.init((int)vs, (int)dm, (int)nb, GQA_HEADS, FFN_DIM, rng);

    if (!rd_fl(p, e, g_model.embed.data(), g_model.embed.size())) return false;
    if (!rd_fl(p, e, g_model.pos_embed.data(), g_model.pos_embed.size())) return false;
    for (int b = 0; b < g_model.num_blocks; b++) {
        auto& B = g_model.blocks[b];
        if (!rd_fl(p, e, B.ln1.gamma.data(), B.ln1.gamma.size())) return false;
        if (!rd_fl(p, e, B.ln2.gamma.data(), B.ln2.gamma.size())) return false;
        if (!rd_fl(p, e, B.attn.q_proj.w.data(), B.attn.q_proj.w.size())) return false;
        if (!rd_fl(p, e, B.attn.q_proj.bias.data(), B.attn.q_proj.bias.size())) return false;
        if (!rd_fl(p, e, B.attn.k_proj.w.data(), B.attn.k_proj.w.size())) return false;
        if (!rd_fl(p, e, B.attn.k_proj.bias.data(), B.attn.k_proj.bias.size())) return false;
        if (!rd_fl(p, e, B.attn.v_proj.w.data(), B.attn.v_proj.w.size())) return false;
        if (!rd_fl(p, e, B.attn.v_proj.bias.data(), B.attn.v_proj.bias.size())) return false;
        if (!rd_fl(p, e, B.attn.out_proj.w.data(), B.attn.out_proj.w.size())) return false;
        if (!rd_fl(p, e, B.attn.out_proj.bias.data(), B.attn.out_proj.bias.size())) return false;
        if (!rd_fl(p, e, B.attn.qn_gamma.data(), B.attn.qn_gamma.size())) return false;
        if (!rd_fl(p, e, B.attn.kn_gamma.data(), B.attn.kn_gamma.size())) return false;
        if (!rd_fl(p, e, B.ffn.fc1.w.data(), B.ffn.fc1.w.size())) return false;
        if (!rd_fl(p, e, B.ffn.fc1.bias.data(), B.ffn.fc1.bias.size())) return false;
        if (!rd_fl(p, e, B.ffn.gate.w.data(), B.ffn.gate.w.size())) return false;
        if (!rd_fl(p, e, B.ffn.gate.bias.data(), B.ffn.gate.bias.size())) return false;
        if (!rd_fl(p, e, B.ffn.fc2.w.data(), B.ffn.fc2.w.size())) return false;
        if (!rd_fl(p, e, B.ffn.fc2.bias.data(), B.ffn.fc2.bias.size())) return false;
        if (!rd_fl(p, e, B.attn_scale.data(), B.attn_scale.size())) return false;
        if (!rd_fl(p, e, B.ffn_scale.data(), B.ffn_scale.size())) return false;
        if (!rd_kit(p, e, B.attn.kit)) return false;
        // [MOE] read MoE params if enabled
        if (MOE_ENABLE) {
            if (!rd_fl(p, e, B.moe_ffn.router.w.data(), B.moe_ffn.router.w.size())) return false;
            if (!rd_fl(p, e, B.moe_ffn.router.bias.data(), B.moe_ffn.router.bias.size())) return false;
            for (int ei = 0; ei < (int)B.moe_ffn.experts.size(); ei++) {
                auto& E = B.moe_ffn.experts[ei];
                if (!rd_fl(p, e, E.fc1.w.data(), E.fc1.w.size())) return false;
                if (!rd_fl(p, e, E.fc1.bias.data(), E.fc1.bias.size())) return false;
                if (!rd_fl(p, e, E.gate.w.data(), E.gate.w.size())) return false;
                if (!rd_fl(p, e, E.gate.bias.data(), E.gate.bias.size())) return false;
                if (!rd_fl(p, e, E.fc2.w.data(), E.fc2.w.size())) return false;
                if (!rd_fl(p, e, E.fc2.bias.data(), E.fc2.bias.size())) return false;
            }
        }
    }
    if (!rd_fl(p, e, g_model.final_ln.gamma.data(), g_model.final_ln.gamma.size())) return false;
    if (!rd_fl(p, e, g_model.lm_head.w.data(), g_model.lm_head.w.size())) return false;
    if (!rd_fl(p, e, g_model.lm_head.bias.data(), g_model.lm_head.bias.size())) return false;
    if (!rd_fl(p, e, g_model.role_head.w.data(), g_model.role_head.w.size())) return false;
    if (!rd_fl(p, e, g_model.role_head.bias.data(), g_model.role_head.bias.size())) return false;
    if (p != e) return false;
    return g_model.params_healthy();
}

static bool write_core(FILE* f) {
    if (!f) return false;
    auto fw = [&](const void* ptr, size_t size, size_t count) -> bool {
        return fwrite(ptr, size, count, f) == count;
    };
    uint32_t m = BIN_MAGIC, v = BIN_VERSION_EFFECTIVE, vs = g_model.vocab_size, dm = g_model.dim, nb = g_model.num_blocks;
    uint32_t vh = g_tokenizer.hash();
    uint32_t mtag = MODERN_BIN_TAG;
    if (!fw(&m, 4, 1)) return false;
    if (!fw(&v, 4, 1)) return false;
    if (!fw(&vs, 4, 1)) return false;
    if (!fw(&dm, 4, 1)) return false;
    if (!fw(&nb, 4, 1)) return false;
    if (!fw(&vh, 4, 1)) return false;
    if (!fw(&mtag, 4, 1)) return false;

    if (!fw(g_model.embed.data(), 4, g_model.embed.size())) return false;
    if (!fw(g_model.pos_embed.data(), 4, g_model.pos_embed.size())) return false;
    for (int b = 0; b < g_model.num_blocks; b++) {
        auto& B = g_model.blocks[b];
        if (!fw(B.ln1.gamma.data(), 4, B.ln1.gamma.size())) return false;
        if (!fw(B.ln2.gamma.data(), 4, B.ln2.gamma.size())) return false;
        if (!fw(B.attn.q_proj.w.data(), 4, B.attn.q_proj.w.size())) return false;
        if (!fw(B.attn.q_proj.bias.data(), 4, B.attn.q_proj.bias.size())) return false;
        if (!fw(B.attn.k_proj.w.data(), 4, B.attn.k_proj.w.size())) return false;
        if (!fw(B.attn.k_proj.bias.data(), 4, B.attn.k_proj.bias.size())) return false;
        if (!fw(B.attn.v_proj.w.data(), 4, B.attn.v_proj.w.size())) return false;
        if (!fw(B.attn.v_proj.bias.data(), 4, B.attn.v_proj.bias.size())) return false;
        if (!fw(B.attn.out_proj.w.data(), 4, B.attn.out_proj.w.size())) return false;
        if (!fw(B.attn.out_proj.bias.data(), 4, B.attn.out_proj.bias.size())) return false;
        if (!fw(B.attn.qn_gamma.data(), 4, B.attn.qn_gamma.size())) return false;
        if (!fw(B.attn.kn_gamma.data(), 4, B.attn.kn_gamma.size())) return false;
        if (!fw(B.ffn.fc1.w.data(), 4, B.ffn.fc1.w.size())) return false;
        if (!fw(B.ffn.fc1.bias.data(), 4, B.ffn.fc1.bias.size())) return false;
        if (!fw(B.ffn.gate.w.data(), 4, B.ffn.gate.w.size())) return false;
        if (!fw(B.ffn.gate.bias.data(), 4, B.ffn.gate.bias.size())) return false;
        if (!fw(B.ffn.fc2.w.data(), 4, B.ffn.fc2.w.size())) return false;
        if (!fw(B.ffn.fc2.bias.data(), 4, B.ffn.fc2.bias.size())) return false;
        if (!fw(B.attn_scale.data(), 4, B.attn_scale.size())) return false;
        if (!fw(B.ffn_scale.data(), 4, B.ffn_scale.size())) return false;
        if (!fw_kit(f, B.attn.kit)) return false;
        // [MOE] write MoE params if enabled
        if (MOE_ENABLE) {
            if (!fw(B.moe_ffn.router.w.data(), 4, B.moe_ffn.router.w.size())) return false;
            if (!fw(B.moe_ffn.router.bias.data(), 4, B.moe_ffn.router.bias.size())) return false;
            for (auto& E : B.moe_ffn.experts) {
                if (!fw(E.fc1.w.data(), 4, E.fc1.w.size())) return false;
                if (!fw(E.fc1.bias.data(), 4, E.fc1.bias.size())) return false;
                if (!fw(E.gate.w.data(), 4, E.gate.w.size())) return false;
                if (!fw(E.gate.bias.data(), 4, E.gate.bias.size())) return false;
                if (!fw(E.fc2.w.data(), 4, E.fc2.w.size())) return false;
                if (!fw(E.fc2.bias.data(), 4, E.fc2.bias.size())) return false;
            }
        }
    }
    if (!fw(g_model.final_ln.gamma.data(), 4, g_model.final_ln.gamma.size())) return false;
    if (!fw(g_model.lm_head.w.data(), 4, g_model.lm_head.w.size())) return false;
    if (!fw(g_model.lm_head.bias.data(), 4, g_model.lm_head.bias.size())) return false;
    if (!fw(g_model.role_head.w.data(), 4, g_model.role_head.w.size())) return false;
    if (!fw(g_model.role_head.bias.data(), 4, g_model.role_head.bias.size())) return false;
    return true;
}

