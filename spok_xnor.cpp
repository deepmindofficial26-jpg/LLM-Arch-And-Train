// File pemanggil: urutan include mempertahankan urutan implementasi asli.
#include "spok_xnor/engine_setup_and_tokenizer.inc"
#include "spok_xnor/dataset.inc"
#include "spok_xnor/rmsnorm.inc"
#include "spok_xnor/linear.inc"
#include "spok_xnor/dropout.inc"
#include "spok_xnor/multi_head_attention.inc"
#include "spok_xnor/feed_forward.inc"
#include "spok_xnor/moe_ffn.inc"           // [NEW] FFNActivations + MoEFFN
#include "spok_xnor/transformer_block.inc"
#include "spok_xnor/transformer_model.inc"
#include "spok_xnor/moe_anomaly.inc"        // [MOE] butuh TrainingCache & g_model
#include "spok_xnor/loss_and_training_helpers.inc"
#include "spok_xnor/serialization.inc"
#include "spok_xnor/training_snapshot.inc"
#include "spok_xnor/sampling_configuration.inc"
#include "spok_xnor/c_api_initialization.inc"
#include "spok_xnor/generation.inc"
#include "spok_xnor/kv_cache.inc"          
#include "spok_xnor/training_statistics.inc"
#include "spok_xnor/checkpoint.inc"
#include "spok_xnor/training_loop.inc"
#include "spok_xnor/native_entrypoint.inc"
  
