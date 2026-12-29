// IREE data-tiling LHS pack for SME2 f32, 2*vl strip (32 on SVL=512).
// Matches linalg.pack:
//   inner_dims_pos = [0, 1], inner_tiles = [2*vl, 1]
//   source MxK row-major -> dest [ceil(M/(2*vl)), K, 2*vl, 1]
// ABI (element offsets and strides, same convention as iree_uk_mma_*):
//   (src_base, src_offset, src_stride0,
//    dst_base, dst_offset,
//    rows, cols)
// Partial strips are zero-padded by tile.reshape.

const std = @import("std");
const vec = std.vec;
const layout = std.layout;
const tile = std.tile;

export fn iree_uk_pack_lhs_arm_sme2_p2vlx1_f32(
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
    const Src = layout.tensorView(sp, layout.rowMajor(rows, src_stride0));
    const Dst = layout.tensorView(dp, layout.zTile(rows, cols, .{ .way = 1, .strip = strip }));
    while (@parallel(.{ .m = tile.divide(rows, strip), .k = tile.divide(cols, cols) })) {
        tile.reshape(tile.view(Dst, .{ .m, .k }), tile.view(Src, .{ .m, .k }));
    }
}
