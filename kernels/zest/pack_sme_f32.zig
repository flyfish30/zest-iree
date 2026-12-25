// f32-only SME2 pack kernels for IREE custom dispatch.
// C ABI matches kernels/pack_sme.zig: enum parameters are enum(i32).
// Only Elem.f32 and headerless RHS are implemented.

const std = @import("std");
const vec = std.vec;
const layout = std.layout;
const tile = std.tile;
const abi = std.abi;

fn packStepContigF32(
    src: [*]u8,
    src_stride: i64,
    dst: [*]u8,
    extent: i64,
    k: i64,
) void {
    const sp: [*]u32 = @ptrCast(src);
    const dp: [*]u32 = @ptrCast(dst);
    const stride = src_stride / 4;
    const row_tile = vec.lanes(vec.auto(u32));
    const Src = layout.tensorView(sp, layout.rowMajor(extent, stride));
    const Dst = layout.tensorView(dp, layout.zTile(extent, k, .{ .way = 1 }));
    if (k > 0) {
        while (@parallel(.{ .m = tile.divide(extent, row_tile), .k = tile.divide(k, k) })) {
            tile.reshape(tile.view(Dst, .{ .m, .k }), tile.view(Src, .{ .m, .k }));
        }
    }
}

inline fn packStripContigF32(
    src: [*]u8,
    src_stride: i64,
    dst: [*]u8,
    cols: i64,
    k: i64,
) void {
    const sp: [*]u32 = @ptrCast(src);
    const dp: [*]u32 = @ptrCast(dst);
    const stride = src_stride / 4;
    const row_tile = vec.lanes(vec.auto(u32));
    const panel_cols = vec.lanes(vec.auto(u32));
    const Src = layout.tensorView(sp, layout.rowMajor(k, stride));
    const Dst = layout.tensorView(dp, layout.zTile(cols, k, .{ .way = 1 }));
    if (k > 0) {
        while (@parallel(.{ .n = tile.divide(cols, panel_cols), .k = tile.divide(k, k) })) {
            tile.reshape(tile.view(Dst, .{ .n, .k }), tile.view(Src, .{ .k, .n }));
        }
    }
}

// `.m_by_k`: A is M×K. `.k_by_m`: A is K×M.
export fn pack_lhs(
    elem: abi.Elem,
    order: abi.LhsOrder,
    src: [*]u8,
    src_stride: i64,
    dst: [*]u8,
    rows: i64,
    k: i64,
) void {
    if (elem != .f32) return;
    switch (order) {
        .m_by_k => packStepContigF32(src, src_stride, dst, rows, k),
        .k_by_m => packStripContigF32(src, src_stride, dst, rows, k),
    }
}

// `.k_by_n`: B is K×N. `.n_by_k`: B is N×K.
// IREE path uses headerless RHS (`elem_bias == .none`).
export fn pack_rhs(
    elem: abi.Elem,
    elem_bias: abi.ElemBias,
    order: abi.RhsOrder,
    src: [*]u8,
    src_stride: i64,
    bias: [*]u8,
    dst: [*]u8,
    cols: i64,
    k: i64,
) void {
    _ = bias;
    if (elem != .f32) return;
    if (elem_bias != .none) return;
    switch (order) {
        .k_by_n => packStripContigF32(src, src_stride, dst, cols, k),
        .n_by_k => packStepContigF32(src, src_stride, dst, cols, k),
    }
}
