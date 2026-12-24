// f32-only SME2 packed GEMM for IREE custom dispatch.
// Supports both overwrite (beta=0, bias_mode=0) and in-place accumulate
// (C += A * B, beta=1, bias_mode=6) directly in ZA tiles.

const std = @import("std");
const vec = std.vec;
const layout = std.layout;
const tile = std.tile;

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
    elem_a: i64,
    elem_b: i64,
    elem_c: i64,
    dst_pack: i64,
    bias_mode: i64,
    has_clamp: i64,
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
    if (elem_a != 5 or elem_b != 5 or elem_c != 5) return;
    if (dst_pack != 0 or has_clamp != 0) return;
    if (bias_mode == 0) {
        gemmSmePackedF32(false, a_packed, b_packed, c, c_stride_row / 4, m, n, k);
    } else if (bias_mode == 6) {
        gemmSmePackedF32AddC(a_packed, b_packed, bias, c, c_stride_row / 4, m, n,
            k);
    }
}
