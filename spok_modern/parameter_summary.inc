// =============================================================================
//  11.8  RINGKASAN PARAMETER (untuk diagnostik / dashboard)
// =============================================================================
static size_t params_per_block(int d, int h) {
    return (size_t)d * h + h        // forget
         + (size_t)d * d + d        // gate
         + h                        // sink
         + d;                       // token-shift
}

static size_t params_total(int d, int h, int nb) {
    return params_per_block(d, h) * (size_t)nb;
}

} // namespace modern
// =============================================================================
//  AKHIR FILE spok_modern.h
// =============================================================================
