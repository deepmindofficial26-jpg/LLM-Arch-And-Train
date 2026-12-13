#pragma once
// File pemanggil: urutan include mempertahankan urutan implementasi asli.
// Catatan: `namespace modern {` dibuka di numeric_primitives.inc dan ditutup di parameter_summary.inc,
// jadi modul-modul di antaranya wajib di-include berurutan seperti di bawah.
#include "spok_modern/includes_and_dependencies.inc"
#include "spok_modern/configuration_constants_block.inc"
#include "spok_modern/numeric_primitives.inc"
#include "spok_modern/cautious_adam_atan2.inc"
#include "spok_modern/small_linear_projection.inc"
#include "spok_modern/token_shift.inc"
#include "spok_modern/attention_kit.inc"
#include "spok_modern/logit_guard.inc"
#include "spok_modern/gradient_selftest.inc"
#include "spok_modern/parameter_summary.inc"
