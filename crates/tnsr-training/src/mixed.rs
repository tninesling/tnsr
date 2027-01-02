//! Shared options, execution counts and storage diagnostics for mixed training.
pub use tnsr_core::graph::mixed::value_dtypes;
use tnsr_tile::tile;
/// Device-independent pattern recognition for a proposed mixed training graph.
/// These counts describe eligible regions, not measured allocations or speed.
#[derive(Debug)]
pub struct TrainingPatterns {
    /// Window width per streaming pair in planner order. Full causal pairs
    /// report their complete sequence length.
    pub windows: Vec<usize>,
    pub swiglu_pairs: usize,
    /// Graph peak after streaming attention lowering, before other fusions.
    /// Includes row statistics and a possible V copy for every pair.
    pub streaming_graph_bytes: Option<usize>,
}

/// Opt-in mixed execution experiments. Existing constructors retain defaults.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MixedOptions {
    /// Fuse closed indexed pointwise DAGs across layout and precision changes.
    pub indexed_fusion: bool,
    /// Fold legal input producers into matrix multiplication operand loads.
    pub contraction_fusion: bool,
    /// Benchmark legal BF16 matrix schedules at construction on private scratch buffers.
    pub autotune_matmuls: bool,
    /// Search order-preserving warp schedules for enabled fused attention softmax passes.
    pub autotune_softmax: bool,
    /// Opt in to per-tensor dynamic E4M3 projections with E5M2 adjoints.
    /// Unsupported shapes stay on the original path. Requires an SM89+ device.
    pub native_fp8: bool,
    /// Persist FP8 words and scales for immutable resident masters between
    /// microbatches. Trades extra device memory for fewer conversion launches.
    pub fp8_weight_cache: bool,
    /// Require exactly this many streaming causal training pairs (zero disables).
    /// Changes BF16 rounding boundaries. Unsupported plans fail before execution
    /// instead of silently allocating dense attention. Requires resident execution.
    pub streaming_attention_layers: usize,
    /// Cooperative CE backward statistics with the original ordered F32 sum.
    pub indexed_loss_cooperative_ordered_backward: bool,
    pub indexed_loss_cooperative_ordered_forward: bool,
    /// Exact four-checkpoint S512/D64 attention union; defaults off.
    pub attention_training_forward_fusion: bool,
    /// Numerical screen of a complete online attention pair. Changes QK/P
    /// checkpoints; retains all original quadratic allocation owners. Off by default.
    pub online_attention_pair_numerical_screen: bool,
    /// Exact closed packed epilogues for qualified online S512/D64/H8 scopes.
    /// Retains every old raw-gradient allocation; disabled by default.
    pub online_attention_packed_backward: bool,
    /// Carry online forward statistics in registers; complete Global pair fallback.
    /// Requires online_attention_pair_numerical_screen; disabled by default.
    pub online_attention_register_statistics: bool,
    /// Exact closed F32 W512 LayerNorm pair, preflighted against the original plan.
    pub layer_norm_pair_fusion: bool,
    /// Reuse a 64x64 tile for proven aligned four-part BF16 Split-K partials.
    pub split_k_bf16_tile_policy: tile::SplitKBf16TilePolicy,
    /// Numerically experimental four-part BF16 Split-K for small rank-two grids.
    /// F32 partials retain exactly one final ordered-sum BF16 rounding boundary.
    pub small_grid_split_k_bf16: bool,
    /// Recompute the closed mixed-storage stable SiLU primitive VJP, retaining
    /// every original BF16 rounding boundary. Disabled by default.
    pub swiglu_pair_fusion: bool,
    /// Pack closed BF16 Q/K/V Narrow gradients without padded global temporaries.
    /// Preserves the original pad casts and ordered BF16 gradient joins.
    pub qkv_grad_pack_fusion: bool,
    /// Bind resident f32 masters directly, retaining active immutable versions
    /// and caching at most two captured address variants. Disabled by default.
    pub direct_master_bindings: bool,
    /// Fuse a closed S512 compact attention VJP through its BF16 score gradient.
    pub attention_softmax_backward_fusion: bool,
    /// Fuse closed causal S512/D64 f32 normalization and its BF16 cast.
    /// Retains f32 probabilities for compact-softmax backward consumers.
    pub attention_softmax_fusion: bool,
    /// Narrow full physical storage contiguously, retaining bijective views.
    /// This changes GEMM operand layout eligibility and needs workload timing.
    pub physical_order_casts: bool,
    /// Compute closed rank-two BF16 MatMul outputs in transposed physical
    /// storage, retaining their original logical views and rounding boundaries.
    pub transposed_bf16_outputs: bool,
    /// Reuse dead GEMM operand shared storage for its epilogue in ordinary
    /// BF16 programs. Disabled by default; does not change schedule selection.
    pub shared_memory_reuse: bool,
    /// Use the bounded synchronous 32x32 tile for eligible N64 BF16 GEMMs.
    pub narrow_bf16_tile: bool,
    /// Repartition eligible ordinary BF16 64x64x32 tiles across eight warps.
    pub bf16_eight_compute_warps: bool,
    /// Keep ordinary BF16 64x64 compute ownership on four declared block warps.
    pub ordinary_bf16_four_warp_block: bool,
    /// Proven full-MN scalar BF16 output address simplification; defaults off.
    pub plain_bf16_output: bool,
    /// Qualified eight-warp 128x128 BF16 Linear with one bias Add, defaults off.
    pub fused_nt128_bias: bool,
    /// Exact two-shape coalesced ldmatrix NT128 replacement after final reuse.
    /// Requires fused_nt128_bias; every rejection retains the complete WMMA kernel.
    pub fused_nt128_bias_ldmatrix: bool,
    /// Exact B32 FFN dX collective-load128x64 plain BF16 kernel; defaults off.
    pub nn128x64_ldmatrix: bool,
    /// Alias one closed BF16 contiguous reshape before a bias Sum. Defaults off.
    pub contiguous_bias_reshape_aliases: bool,
    /// Bounded rank-two BF16 reuse tiles, before ordinary layout/pipeline policy.
    pub medium_bf16_tile_policy: tile::MediumBf16TilePolicy,
    /// Larger ordinary BF16 rectangles; requires explicit shared arena reuse.
    pub large_bf16_tile_policy: tile::LargeBf16TilePolicy,
    /// Exact S512/D64 batched attention rectangles; requires shared arena reuse.
    pub batched_attention_bf16_tile_policy: tile::BatchedAttentionBf16TilePolicy,
    /// Group independent columns of eligible Block128 reductions.
    pub column_reduction_policy: tile::ColumnReductionPolicy,
    /// Compact completed resident execution prefixes during construction to
    /// avoid retaining the full unpooled payload before final lifetime reuse.
    pub incremental_allocation_reuse: bool,
}

/// Counts of installed native FP8 work per complete graph execution.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Fp8Info {
    pub forward: usize,
    pub input_gradient: usize,
    pub weight_gradient: usize,
    pub packs: usize,
    pub reused_packs: usize,
    pub calibrations: usize,
    pub reused_scales: usize,
    /// Persistent weight packs, calibration reductions and pinned bytes.
    pub cached_weight_packs: usize,
    pub cached_weight_calibrations: usize,
    pub weight_cache_kernels: usize,
    pub weight_cache_bytes: usize,
    /// Complete training launches since construction. Partial validation
    /// never populates the weight cache or contributes to these counters.
    pub weight_cache_hits: usize,
    pub weight_cache_misses: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct MixedInfo {
    /// Unique measurements and cache hits during construction, before graph capture.
    pub autotune_reports: Vec<String>,
    pub autotune_cache_hits: usize,
    pub autotune_replacements: usize,
    pub fp8: Fp8Info,
    pub streaming_attention_pairs: usize,
    /// Subset reading shared K/V heads directly from compact storage.
    pub streaming_grouped_attention_pairs: usize,
    pub streaming_attention_workspace_bytes: usize,
    /// Actually installed complete three-kernel numerical-screen pairs.
    pub online_attention_pair_numerical_screen_pairs: usize,
    pub online_attention_register_statistics_pairs: usize,
    pub online_attention_global_statistics_pairs: usize,
    pub online_attention_register_statistics_fallback_pairs: usize,
    pub online_attention_register_statistics_rejections: Vec<String>,
    pub online_attention_packed_backward_regions: usize,
    pub online_attention_packed_backward_fallback_regions: usize,
    pub online_attention_packed_backward_pack_kernels_removed: usize,
    pub online_attention_packed_backward_rejections: Vec<String>,
    pub online_attention_pair_numerical_screen_async16_pairs: usize,
    pub online_attention_pair_numerical_screen_scalar_pairs: usize,
    pub online_attention_pair_numerical_screen_fallback_pairs: usize,
    pub online_attention_pair_numerical_screen_workspace_bytes: usize,
    /// Original output node IDs and strict admission reasons, not requested flags.
    pub online_attention_pair_numerical_screen_rejections: Vec<String>,
    pub attention_training_forward_regions: usize,
    pub attention_training_forward_fallback_regions: usize,
    pub attention_training_forward_materializations: usize,
    pub indexed_loss_cooperative_ordered_backward_programs: usize,
    pub indexed_loss_cooperative_ordered_forward_programs: usize,
    pub contiguous_bias_reshape_alias_steps: usize,
    pub contiguous_bias_reshape_fallback_steps: usize,
    pub contiguous_bias_reshape_avoided_bytes: usize,
    pub fused_nt128_bias_programs: usize,
    pub fused_nt128_bias_fallback_programs: usize,
    pub fused_nt128_bias_rejections: Vec<String>,
    /// Actually installed ldmatrix kernels, included in fused_nt128_bias_programs.
    pub fused_nt128_bias_ldmatrix_programs: usize,
    pub fused_nt128_bias_ldmatrix_fallback_programs: usize,
    pub fused_nt128_bias_ldmatrix_rejections: Vec<String>,
    pub fused_nt128_bias_ldmatrix_selections: Vec<String>,
    pub nn128x64_ldmatrix_programs: usize,
    pub nn128x64_ldmatrix_fallback_programs: usize,
    pub nn128x64_ldmatrix_rejections: Vec<String>,
    pub nn128x64_ldmatrix_selections: Vec<String>,
    pub plain_bf16_output_programs: usize,
    pub plain_bf16_output_fallback_programs: usize,
    /// Actually selected 64x64 Split-K partial kernels, excluding the reducer.
    pub split_k_square64_programs: usize,
    /// Requested Split-K programs retaining the complete baseline, including
    /// existing 64x64 and other out-of-scope schedule families.
    pub split_k_square64_fallback_programs: usize,
    /// Actually installed experimental rectangle partials, excluding reducers.
    pub split_k_rectangle128x64_programs: usize,
    pub split_k_rectangle128x64_fallback_programs: usize,
    pub split_k_rectangle128x64_rejections: Vec<String>,
    pub split_k_rectangle128x64_selections: Vec<String>,
    /// Installed small-grid split MatMuls, each with one separate reducer.
    pub small_grid_split_k_programs: usize,
    /// Shape-eligible small-grid requests retaining the complete ordinary path.
    pub small_grid_split_k_fallback_programs: usize,
    pub layer_norm_pair_forward_regions: usize,
    pub layer_norm_pair_backward_regions: usize,
    pub layer_norm_pair_fallback_regions: usize,
    pub swiglu_pair_forward_regions: usize,
    pub swiglu_pair_backward_regions: usize,
    pub qkv_grad_pack_regions: usize,
    /// Unique physical resident masters, excluded from the owned f32 payload.
    pub direct_master_parameters: usize,
    pub direct_master_bytes: usize,
    pub direct_capture_hits: usize,
    /// Includes the initial preparation capture, then newly captured address tuples.
    pub direct_capture_misses: usize,
    pub direct_capture_variants: usize,
    pub attention_softmax_backward_regions: usize,
    pub attention_softmax_regions: usize,
    pub physical_order_cast_materializations: usize,
    pub bf16_master_shadow_cast_aliases: usize,
    pub bf16_master_shadow_alias_bytes: usize,
    pub transposed_bf16_output_programs: usize,
    pub bf16_eight_compute_warp_programs: usize,
    /// Actually installed ordinary 128-thread MatMul kernels across programs.
    pub ordinary_bf16_four_warp_programs: usize,
    pub medium_bf16_square_programs: usize,
    pub medium_bf16_tall_programs: usize,
    pub large_bf16_tall_programs: usize,
    pub large_bf16_wide_programs: usize,
    pub large_bf16_square128_streamed_programs: usize,
    pub large_bf16_square128_streamed_fallback_programs: usize,
    pub batched_attention_score_programs: usize,
    pub batched_attention_query_width_programs: usize,
    pub batched_attention_width_query_programs: usize,
    pub batched_attention_tall_programs: usize,
    pub batched_attention_wide_programs: usize,
    pub column_reduction_four_regions: usize,
    pub column_reduction_eight_regions: usize,
    /// Private temporary allocations replaced by nonoverlapping live ranges.
    pub reused_allocations: usize,
    /// Retained tensor payload before resident lifetime reuse (not peak process memory).
    pub unpooled_bytes: usize,
    /// Owned tensor storage across lifetime compaction passes.
    pub reuse: crate::memory::ReuseProfile,
    pub exact_index_bytes: usize,
    pub immutable_source_bytes: usize,
    pub kernels: usize,
    pub f32_bytes: usize,
    pub bf16_bytes: usize,
    pub replay: bool,
    /// Programs whose emitted PTX contains native BF16 MMA instructions.
    /// Active ordinary typed Program<D> islands; custom attention regions are
    /// counted separately and may each contain two logical MMA operations.
    pub bf16_tensor_core_programs: usize,
}

/// Transfers outside timed graph execution.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct MixedTransfers {
    pub f32_uploads: usize,
    pub f32_bytes: usize,
    pub index_uploads: usize,
    pub index_bytes: usize,
    pub parameter_copies: usize,
    pub parameter_bytes: usize,
    pub upload_seconds: f64,
    pub parameter_refresh_seconds: f64,
}
