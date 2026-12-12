// =============================================================================
//  §C1 — TANGGA SKALA RUNTIME  [Poin 5]
// -----------------------------------------------------------------------------
//  d/nb/heads/fd adalah argumen RUNTIME engine, bukan constexpr. Karena itu
//  beberapa ukuran model bisa diuji dalam SATU binary, tanpa recompile.
//  Batas keras (diverifikasi dari kode engine):
//    d  <= DIM      -> pos_embed[MAXLEN*DIM] & load_core menolak dm != DIM
//    fd <= FFN_DIM  -> buffer fh(FFN_DIM) di TransformerBlock berukuran tetap
//    d % heads == 0 dan (d/heads) % 2 == 0 -> syarat RoPE
//  PENTING: rung terskala TIDAK boleh memakai spok_export_bin/import_bin.
//  Snapshot in-memory tetap valid karena memakai ukuran aktual.
// =============================================================================
static bool scale_valid(int d, int heads, int nb, int fd) {
    if (d <= 0 || heads <= 0 || nb <= 0 || fd <= 0) return false;
    if (d > DIM || fd > FFN_DIM) return false;
    if (nb < 1 || nb > 32) return false;
    if (d % heads != 0) return false;
    if ((d / heads) % 2 != 0) return false;
    return true;
}

static bool scale_is_default() {
    return g_scale.d == DIM && g_scale.heads == GQA_HEADS &&
           g_scale.nb == N_BLOCKS && g_scale.fd == FFN_DIM;
}

static void reinit_scaled(int d, int heads, int nb, int fd, int seed = SEED) {
    if (!scale_valid(d, heads, nb, fd)) { reinit_model(seed); return; }
    std::mt19937 rng(seed);
    g_model.init((int)g_tokenizer.id2word.size(), d, nb, heads, fd, rng);
    g_scale.d = d; g_scale.heads = heads; g_scale.nb = nb; g_scale.fd = fd;
    g_snapshot.clear();
}

// Estimasi MAC forward per token (untuk throughput MAC/s).
static double est_fwd_macs_per_token(int L) {
    const double d  = (double)g_model.dim;
    const double fd = (double)g_scale.fd;
    const double H  = (double)g_scale.heads;
    const double nb = (double)g_model.num_blocks;
    const double V  = (double)g_model.vocab_size;
    const double LL = (double)(L > 0 ? L : 1);
    const double per_block = 4.0*d*d + 3.0*d*fd + d*H + d*d + d*LL;
    return nb * per_block + d * V;
}

