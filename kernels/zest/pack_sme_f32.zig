// f32-only SME2 pack kernels for IREE custom dispatch.
// C ABI matches kernels/pack_sme.zig, but only elem=5 (f32) is implemented.
// 32-bit pack paths use [*]u32, matching the original width-shared layout.

const std = @import("std");
const vec = std.vec;
const layout = std.layout;
const tile = std.tile;

const f32_elem: i64 = 5;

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

// `order` 0: A is M×K. `order` 1: A is K×M.
export fn pack_lhs(elem: i64, order: i64, src: [*]u8, src_stride: i64, dst: [*]u8, rows: i64, k: i64) void {
    if (elem != f32_elem) return;
    if (order == 0) packStepContigF32(src, src_stride, dst, rows, k);
    if (order == 1) packStripContigF32(src, src_stride, dst, rows, k);
}

// `order` 0: B is K×N. `order` 1: B is N×K.
// First-stage IREE path uses headerless RHS (`elem_bias == -1`).
export fn pack_rhs(
    elem: i64,
    elem_bias: i64,
    order: i64,
    src: [*]u8,
    src_stride: i64,
    bias: [*]u8,
    dst: [*]u8,
    cols: i64,
    k: i64,
) void {
    _ = bias;
    if (elem != f32_elem) return;
    if (elem_bias != -1) return;
    if (order == 0) packStripContigF32(src, src_stride, dst, cols, k);
    if (order == 1) packStepContigF32(src, src_stride, dst, cols, k);
}
