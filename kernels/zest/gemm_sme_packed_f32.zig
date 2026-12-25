// f32-only SME2 packed GEMM for IREE custom dispatch.
// C ABI matches kernels/gemm_sme_packed.zig: enum parameters are enum(i32).
// Official BiasMode has no C_init matrix mode, so accumulate stays on a
// separate export instead of passing an out-of-range bias_mode.

const std = @import("std");
const vec = std.vec;
const layout = std.layout;
const tile = std.tile;
const abi = std.abi;

fn gemmSmePackedF32(
    comptime accumulate: bool,
    a_packed: [*]u8,
    b_packed: [*]u8,
    c: [*]u8,
    c_elems: i64,
    m: i64,
    n: i64,
    k: i64,
) void {
    const ap: [*]f32 = @ptrCast(a_packed);
    const bp: [*]f32 = @ptrCast(b_packed);
    const cp: [*]f32 = @ptrCast(c);
    const vl = vec.lanes(vec.auto(f32));
    const A = layout.tensorView(ap, layout.zTile(m, k, .{ .way = 1 }));
    const B = layout.tensorView(bp, layout.zTile(n, k, .{ .way = 1 }));
    const Crow = layout.tensorView(cp, layout.rowMajor(m, c_elems));

    while (@parallel(.{ .m = tile.divide(m, 2 * vl), .n = tile.divide(n, 2 * vl) }, .{
        .swizzle = .auto,
    })) {
        const acc = tile.regTile(f32, .{ 2 * vl, 2 * vl });
        if (accumulate) {
            tile.load(acc, tile.view(Crow, .{ .m, .n }));
        } else {
            tile.zero(acc);
        }
        while (@serial(.{ .k = tile.divide(k, k) }, .{ .pipeline = 2 })) {
            tile.mopa(acc, tile.view(A, .{ .m, .k }), tile.view(B, .{ .n, .k }));
        }
        tile.store(tile.view(Crow, .{ .m, .n }), acc);
    }
}

fn gemmSmePackedF32AddC(
    a_packed: [*]u8,
    b_packed: [*]u8,
    c_init: [*]u8,
    c: [*]u8,
    c_elems: i64,
    m: i64,
    n: i64,
    k: i64,
) void {
    const ap: [*]f32 = @ptrCast(a_packed);
    const bp: [*]f32 = @ptrCast(b_packed);
    const cip: [*]f32 = @ptrCast(c_init);
    const cp: [*]f32 = @ptrCast(c);
    const vl = vec.lanes(vec.auto(f32));
    const A = layout.tensorView(ap, layout.zTile(m, k, .{ .way = 1 }));
    const B = layout.tensorView(bp, layout.zTile(n, k, .{ .way = 1 }));
    const Cin = layout.tensorView(cip, layout.rowMajor(m, c_elems));
    const Crow = layout.tensorView(cp, layout.rowMajor(m, c_elems));

    while (@parallel(.{ .m = tile.divide(m, 2 * vl), .n = tile.divide(n, 2 * vl) }, .{
        .swizzle = .auto,
    })) {
        const acc = tile.regTile(f32, .{ 2 * vl, 2 * vl });
        tile.load(acc, tile.view(Cin, .{ .m, .n }));
        while (@serial(.{ .k = tile.divide(k, k) }, .{ .pipeline = 2 })) {
            tile.mopa(acc, tile.view(A, .{ .m, .k }), tile.view(B, .{ .n, .k }));
        }
        tile.store(tile.view(Crow, .{ .m, .n }), acc);
    }
}

export fn gemm_sme_packed(
    elem_a: abi.Elem,
    elem_b: abi.Elem,
    elem_c: abi.Elem,
    dst_pack: abi.DstLayout,
    bias_mode: abi.BiasMode,
    has_clamp: abi.Clamp,
    a_packed: [*]u8,
    b_packed: [*]u8,
    bias: [*]u8,
    c: [*]u8,
    c_stride_row: i64,
    m: i64,
    n: i64,
    k: i64,
    clamp_bounds: [*]u8,
) void {
    _ = bias;
    _ = clamp_bounds;
    if (elem_a != .f32 or elem_b != .f32 or elem_c != .f32) return;
    if (dst_pack != .row_major or has_clamp != .off) return;
    if (bias_mode != .none) return;
    gemmSmePackedF32(false, a_packed, b_packed, c, c_stride_row / 4, m, n, k);
}

// Local entry for C = A*B + C_init. Kept off the official BiasMode enum so
// callers never pass an out-of-range discriminant into gemm_sme_packed.
export fn gemm_sme_packed_add_c_f32(
    a_packed: [*]u8,
    b_packed: [*]u8,
    c_init: [*]u8,
    c: [*]u8,
    c_stride_row: i64,
    m: i64,
    n: i64,
    k: i64,
) void {
    gemmSmePackedF32AddC(a_packed, b_packed, c_init, c, c_stride_row / 4, m, n, k);
}
