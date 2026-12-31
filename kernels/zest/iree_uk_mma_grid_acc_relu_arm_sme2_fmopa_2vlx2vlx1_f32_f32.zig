// IREE SME2 f32 grid MMA ukernel with fused ReLU, out-of-place accumulation.
// Output: packed ACC [m_tiles, n_tiles, 2VL, 2VL].
// See sme2_grid_mma.zig for layouts and flags.

const common = @import("sme2_grid_mma.zig");

export fn iree_uk_mma_grid_acc_relu_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
    lhs_base: [*]u8,
    lhs_offset: i64,
    lhs_stride0: i64,
    rhs_base: [*]u8,
    rhs_offset: i64,
    rhs_stride0: i64,
    init_base: [*]u8,
    init_offset: i64,
    init_stride0: i64,
    acc_base: [*]u8,
    acc_offset: i64,
    acc_stride0: i64,
    m_tiles: i64,
    n_tiles: i64,
    k: i64,
) void {
    common.gridImpl(3, lhs_base, lhs_offset, lhs_stride0, rhs_base, rhs_offset, rhs_stride0, init_base, init_offset, init_stride0, acc_base, acc_offset, acc_stride0, m_tiles, n_tiles, k);
}
