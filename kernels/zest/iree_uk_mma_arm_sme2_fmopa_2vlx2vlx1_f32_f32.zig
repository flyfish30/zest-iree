// IREE inner_tiled bitcode ukernel for SME2 f32 outer product (2*vl x 2*vl x 1).
// Workgroup ABI (16 arguments, the Zest call limit):
//   (lhs_base, lhs_offset,
//    rhs_base, rhs_offset,
//    cinit_base, cinit_offset, cinit_stride0,
//    c_base, c_offset, c_stride0,
//    k_outer, m_tiles, n_tiles, k_inner,
//    c_rows, c_cols)
// One call covers the workgroup tile grid, loads packed C_init, and stores the
// valid row-major C slice directly. Partial edge tiles are predicated.

const std = @import("std");
const vec = std.vec;
const layout = std.layout;
const tile = std.tile;

export fn iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
    lhs_base: [*]u8,
    lhs_offset: i64,
    rhs_base: [*]u8,
    rhs_offset: i64,
    cinit_base: [*]u8,
    cinit_offset: i64,
    cinit_stride0: i64,
    c_base: [*]u8,
    c_offset: i64,
    c_stride0: i64,
    k_outer: i32,
    m_tiles: i32,
    n_tiles: i32,
    k_inner: i32,
    c_rows: i64,
    c_cols: i64,
) void {
    const k_outer_64: i64 = @intCast(k_outer);
    const m_max: i64 = @intCast(m_tiles);
    const n_max: i64 = @intCast(n_tiles);
    const k_inner_64: i64 = @intCast(k_inner);
    if (k_outer_64 <= 0 or m_max <= 0 or n_max <= 0 or k_inner_64 <= 0) return;
    if (cinit_stride0 <= 0 or c_stride0 <= 0 or c_rows <= 0 or c_cols <= 0) return;

    const vl = vec.lanes(vec.auto(f32));
    const tile_dim = 2 * vl;
    const tile_elems = tile_dim * tile_dim;
    const k_total = k_outer_64 * k_inner_64;
    const panel_elems = k_total * tile_dim;

    const lhs_start = lhs_base + lhs_offset * @sizeOf(f32);
    const rhs_start = rhs_base + rhs_offset * @sizeOf(f32);
    const cinit_start = cinit_base + cinit_offset * @sizeOf(f32);
    const c_start = c_base + c_offset * @sizeOf(f32);

    const cp: [*]f32 = @ptrCast(c_start);
    // Physical row pitch is c_stride0. The parallel N axis still stops at the
    // valid width c_cols, so a workgroup slice does not write the next panel.
    const Crow = layout.tensorView(cp, layout.rowMajor(c_rows, c_stride0));

    while (@parallel(.{ .m = tile.divide(c_rows, tile_dim), .n = tile.divide(c_cols, tile_dim) }, .{
        .swizzle = .auto,
    })) {
        const mi = tile.origin(.m) / tile_dim;
        const ni = tile.origin(.n) / tile_dim;
        const ap: [*]f32 = @ptrCast(lhs_start + mi * panel_elems * @sizeOf(f32));
        const bp: [*]f32 = @ptrCast(rhs_start + ni * panel_elems * @sizeOf(f32));
        const ip: [*]f32 = @ptrCast(cinit_start + (mi * cinit_stride0 + ni * tile_elems) * @sizeOf(f32));
        const A = layout.tensorView(ap, layout.zTile(tile_dim, k_total, .{ .way = 1, .strip = tile_dim }));
        const B = layout.tensorView(bp, layout.zTile(tile_dim, k_total, .{ .way = 1, .strip = tile_dim }));
        const Cin = layout.tensorView(ip, layout.rowMajor(tile_dim, tile_dim));

        const acc = tile.regTile(f32, .{ tile_dim, tile_dim });
        while (@serial(.{ .mt = tile.divide(tile_dim, tile_dim), .nt = tile.divide(tile_dim, tile_dim) })) {
            tile.load(acc, tile.view(Cin, .{ .mt, .nt }));
            while (@serial(.{ .k = tile.divide(k_total, k_total) })) {
                tile.mopa(acc, tile.view(A, .{ .mt, .k }), tile.view(B, .{ .nt, .k }));
            }
        }
        tile.store(tile.view(Crow, .{ .m, .n }), acc);
    }
}
