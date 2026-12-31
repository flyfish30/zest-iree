// Shared implementation of the IREE SME2 f32 grid MMA ukernels.
//
// One call computes an (m_tiles x n_tiles) grid of 2VL x 2VL tiles chosen by
// IREE. All offsets and strides are in elements.
//   LHS: [m_tiles, k, 2VL, 1], panel stride lhs_stride0
//   RHS: [n_tiles, k, 2VL, 1], panel stride rhs_stride0
//   ACC (packed):    [m_tiles, n_tiles, 2VL, 2VL], tile-row stride acc_stride0
//   ACC (row-major): [rows, cols], row stride acc_stride0
// flags bit 0 (ACCUMULATE): add to the existing ACC contents.
// The `_acc` entries read the initial ACC from a separate operand instead,
// which saves the copy IREE inserts when a read-only ACC is updated in place.

const std = @import("std");
const vec = std.vec;
const layout = std.layout;
const tile = std.tile;

// `mode`: bit 0 accumulate, bit 1 relu, bit 2 row-major output. Callers pass
// constants for bits 1 and 2, so LLVM specializes each entry.
// `extent0`/`extent1` count tiles for packed output and elements otherwise.
pub fn gridImpl(
    mode: i32,
    lhs_base: [*]u8,
    lhs_offset: i64,
    lhs_stride0: i64,
    rhs_base: [*]u8,
    rhs_offset: i64,
    rhs_stride0: i64,
    in_base: [*]u8,
    in_offset: i64,
    in_stride0: i64,
    out_base: [*]u8,
    out_offset: i64,
    out_stride0: i64,
    extent0: i64,
    extent1: i64,
    k: i64,
) void {
    if (extent0 <= 0 or extent1 <= 0) return;
    const accumulate = (mode & 1) != 0;
    const relu = (mode & 2) != 0;
    const row_major = (mode & 4) != 0;
    const td = 2 * vec.lanes(vec.auto(f32));
    const scale: i64 = if (row_major) 1 else td;
    const rows = extent0 * scale;
    const cols = extent1 * scale;
    // ReLU as clamp(x, 0, +inf). Zest has no infinity literal, so derive it.
    const lo: f32 = 0.0;
    const one: f32 = 1.0;
    const hi: f32 = one / lo;
    const lhs = lhs_base + lhs_offset * 4;
    const rhs = rhs_base + rhs_offset * 4;
    const in = in_base + in_offset * 4;
    const out = out_base + out_offset * 4;
    const ip: [*]f32 = @ptrCast(in);
    const op: [*]f32 = @ptrCast(out);
    const Irow = layout.tensorView(ip, layout.rowMajor(rows, in_stride0));
    const Crow = layout.tensorView(op, layout.rowMajor(rows, out_stride0));

    while (@parallel(.{ .m = tile.divide(rows, td), .n = tile.divide(cols, td) })) {
        const mi = tile.origin(.m) / td;
        const ni = tile.origin(.n) / td;
        const ap: [*]f32 = @ptrCast(lhs + mi * lhs_stride0 * 4);
        const bp: [*]f32 = @ptrCast(rhs + ni * rhs_stride0 * 4);
        const jp: [*]f32 = @ptrCast(in + (mi * in_stride0 + ni * td * td) * 4);
        const cp: [*]f32 = @ptrCast(out + (mi * out_stride0 + ni * td * td) * 4);
        const A = layout.tensorView(ap, layout.zTile(td, k, .{ .way = 1, .strip = td }));
        const B = layout.tensorView(bp, layout.zTile(td, k, .{ .way = 1, .strip = td }));
        const Ip = layout.tensorView(jp, layout.rowMajor(td, td));
        const Cp = layout.tensorView(cp, layout.rowMajor(td, td));

        const acc = tile.regTile(f32, .{ td, td });
        if (row_major) {
            if (accumulate) {
                tile.load(acc, tile.view(Irow, .{ .m, .n }));
            } else {
                tile.zero(acc);
            }
        }
        while (@serial(.{ .mt = tile.divide(td, td), .nt = tile.divide(td, td) })) {
            if (!row_major) {
                if (accumulate) {
                    tile.load(acc, tile.view(Ip, .{ .mt, .nt }));
                } else {
                    tile.zero(acc);
                }
            }
            if (k > 0) {
                while (@serial(.{ .k = tile.divide(k, k) })) {
                    tile.mopa(acc, tile.view(A, .{ .mt, .k }), tile.view(B, .{ .nt, .k }));
                }
            }
            if (relu) tile.clamp(acc, lo, hi);
            if (!row_major) tile.store(tile.view(Cp, .{ .mt, .nt }), acc);
        }
        if (row_major) tile.store(tile.view(Crow, .{ .m, .n }), acc);
    }
}
