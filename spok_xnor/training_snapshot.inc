// =========================================================
// SNAPSHOT
// =========================================================
static std::vector<float> g_snapshot;

static size_t snapshot_expected_size() {
    size_t n = g_model.embed.size();
    n += g_model.pos_embed.size();
    for (auto& B : g_model.blocks) {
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
        // [MOE] MoE params (dense fields above are empty in MoE mode)
        if (MOE_ENABLE) {
            n += B.moe_ffn.router.w.size() + B.moe_ffn.router.bias.size();
            for (auto& E : B.moe_ffn.experts) {
                n += E.fc1.w.size() + E.fc1.bias.size();
                n += E.gate.w.size() + E.gate.bias.size();
                n += E.fc2.w.size() + E.fc2.bias.size();
            }
        }
    }
    n += g_model.final_ln.gamma.size();
    n += g_model.lm_head.w.size() + g_model.lm_head.bias.size();
    n += g_model.role_head.w.size() + g_model.role_head.bias.size();
    return n;
}

static void snapshot_save() {
    g_snapshot.clear();
    auto push = [&](const std::vector<float>& v) { g_snapshot.insert(g_snapshot.end(), v.begin(), v.end()); };
    push(g_model.embed);
    push(g_model.pos_embed);
    for (auto& B : g_model.blocks) {
        push(B.ln1.gamma); push(B.ln2.gamma);
        push(B.attn.q_proj.w); push(B.attn.q_proj.bias);
        push(B.attn.k_proj.w); push(B.attn.k_proj.bias);
        push(B.attn.v_proj.w); push(B.attn.v_proj.bias);
        push(B.attn.out_proj.w); push(B.attn.out_proj.bias);
        push(B.attn.qn_gamma); push(B.attn.kn_gamma);
        push(B.ffn.fc1.w); push(B.ffn.fc1.bias);
        push(B.ffn.gate.w); push(B.ffn.gate.bias);
        push(B.ffn.fc2.w); push(B.ffn.fc2.bias);
        push(B.attn_scale); push(B.ffn_scale);
        B.attn.kit.export_params(g_snapshot);
        // [MOE] snapshot MoE params
        if (MOE_ENABLE) {
            push(B.moe_ffn.router.w); push(B.moe_ffn.router.bias);
            for (auto& E : B.moe_ffn.experts) {
                push(E.fc1.w); push(E.fc1.bias);
                push(E.gate.w); push(E.gate.bias);
                push(E.fc2.w); push(E.fc2.bias);
            }
        }
    }
    push(g_model.final_ln.gamma); push(g_model.lm_head.w); push(g_model.lm_head.bias);
    push(g_model.role_head.w); push(g_model.role_head.bias);
}

static void snapshot_load() {
    if (g_snapshot.empty()) return;
    if (g_snapshot.size() != snapshot_expected_size()) {
        printf("[MSP-2] Snapshot size mismatch (%zu vs %zu) -> restore dibatalkan\n",
               g_snapshot.size(), snapshot_expected_size());
        return;
    }
    size_t o = 0;
    auto pull = [&](std::vector<float>& v) { for (size_t i = 0; i < v.size(); i++) v[i] = g_snapshot[o++]; };
    pull(g_model.embed);
    pull(g_model.pos_embed);
    for (auto& B : g_model.blocks) {
        pull(B.ln1.gamma); pull(B.ln2.gamma);
        pull(B.attn.q_proj.w); pull(B.attn.q_proj.bias);
        pull(B.attn.k_proj.w); pull(B.attn.k_proj.bias);
        pull(B.attn.v_proj.w); pull(B.attn.v_proj.bias);
        pull(B.attn.out_proj.w); pull(B.attn.out_proj.bias);
        pull(B.attn.qn_gamma); pull(B.attn.kn_gamma);
        pull(B.ffn.fc1.w); pull(B.ffn.fc1.bias);
        pull(B.ffn.gate.w); pull(B.ffn.gate.bias);
        pull(B.ffn.fc2.w); pull(B.ffn.fc2.bias);
        pull(B.attn_scale); pull(B.ffn_scale);
        {
            size_t n = B.attn.kit.param_count();
            const float* fp = g_snapshot.data() + o;
            const float* fe = fp + n;
            B.attn.kit.import_params(fp, fe);
            o += n;
        }
        // [MOE] restore MoE params
        if (MOE_ENABLE) {
            pull(B.moe_ffn.router.w); pull(B.moe_ffn.router.bias);
            for (auto& E : B.moe_ffn.experts) {
                pull(E.fc1.w); pull(E.fc1.bias);
                pull(E.gate.w); pull(E.gate.bias);
                pull(E.fc2.w); pull(E.fc2.bias);
            }
        }
    }
    pull(g_model.final_ln.gamma); pull(g_model.lm_head.w); pull(g_model.lm_head.bias);
    pull(g_model.role_head.w); pull(g_model.role_head.bias);
}

