// IREE data-tiling RHS pack for SME2 f32, 2*vl strip (32 on SVL=512).
// Matches linalg.pack:
//   inner_dims_pos = [1, 0], outer_dims_perm = [1, 0], inner_tiles = [2*vl, 1]
//   source KxN row-major -> dest [ceil(N/(2*vl)), K, 2*vl, 1]
// ABI (element offsets and strides):
//   (src_base, src_offset, src_stride0,
//    dst_base, dst_offset,
//    rows, cols)
// `rows` is K and `cols` is N. `src_stride0` is the source row stride in
// elements (N for a contiguous KxN matrix). Partial strips are zero-padded.

const std = @import("std");
const vec = std.vec;
const layout = std.layout;
const tile = std.tile;

export fn iree_uk_pack_rhs_arm_sme2_p2vlx1_f32(
    src_base: [*]u8,
    src_offset: i64,
    src_stride0: i64,
    dst_base: [*]u8,
    dst_offset: i64,
    rows: i64,
    cols: i64,
) void {
    if (rows <= 0 or cols <= 0) return;

    const src = src_base + src_offset * @sizeOf(f32);
    const dst = dst_base + dst_offset * @sizeOf(f32);
    const sp: [*]f32 = @ptrCast(src);
    const dp: [*]f32 = @ptrCast(dst);
    const strip = 2 * vec.lanes(vec.auto(f32));
    // Source view is K rows by N columns. Destination z-tile extent is N.
    const Src = layout.tensorView(sp, layout.rowMajor(rows, src_stride0));
    const Dst = layout.tensorView(dp, layout.zTile(cols, rows, .{ .way = 1, .strip = strip }));
    while (@parallel(.{ .n = tile.divide(cols, strip), .k = tile.divide(rows, rows) })) {
        tile.reshape(tile.view(Dst, .{ .n, .k }), tile.view(Src, .{ .k, .n }));
    }
}
