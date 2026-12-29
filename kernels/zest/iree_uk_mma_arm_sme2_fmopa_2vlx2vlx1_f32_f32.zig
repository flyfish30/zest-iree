// IREE inner_tiled bitcode ukernel for SME2 f32 outer product (2*vl x 2*vl x 1).
// ABI matches IREE handleInnerTiledMmaUkernel (IREECPUAttrs.cpp):
//   (lhs_base, lhs_offset, rhs_base, rhs_offset, acc_base, acc_offset,
//    k_outer, intrinsics_m, intrinsics_n, intrinsics_k)
// All offsets are in element units. ACC is contiguous row-major (2*vl x 2*vl)
// per (m, n) intrinsic fragment, and LHS/RHS use KleidiAI p2vlxW (strip = 2*vl)
// packed layout matching IREE DataTiledMMAAttr default inner-tile layout.
// The tile extent is runtime SVL-dependent: VL = lanes(f32), tile = 2*VL.

const std = @import("std");
const vec = std.vec;
const layout = std.layout;
const tile = std.tile;

fn ireeMmaSme2Impl(
    comptime ElemA: type,
    comptime ElemB: type,
    comptime ElemAcc: type,
    lhs_base: [*]u8,
    lhs_offset: i64,
    rhs_base: [*]u8,
    rhs_offset: i64,
    acc_base: [*]u8,
    acc_offset: i64,
    k_outer: i32,
    intrinsics_m: i32,
    intrinsics_n: i32,
    intrinsics_k: i32,
) void {
    const k_outer_64: i64 = @intCast(k_outer);
    const im_max: i64 = @intCast(intrinsics_m);
    const in_max: i64 = @intCast(intrinsics_n);
    const ik_max: i64 = @intCast(intrinsics_k);
    if (k_outer_64 <= 0 or im_max <= 0 or in_max <= 0 or ik_max <= 0) return;

    const way = @sizeOf(ElemAcc) / @sizeOf(ElemA);
    const vl = vec.lanes(vec.auto(ElemAcc));
    const tile_dim = 2 * vl;
    const tile_elems = tile_dim * tile_dim;

    const lhs_start = lhs_base + lhs_offset * @sizeOf(ElemA);
    const rhs_start = rhs_base + rhs_offset * @sizeOf(ElemB);
    const acc_start = acc_base + acc_offset * @sizeOf(ElemAcc);

    if (im_max == 1 and in_max == 1) {
        const k_total = k_outer_64 * ik_max * way;
        const ap: [*]ElemA = @ptrCast(lhs_start);
        const bp: [*]ElemB = @ptrCast(rhs_start);
        const cp: [*]ElemAcc = @ptrCast(acc_start);
        const A = layout.tensorView(ap, layout.zTile(tile_dim, k_total, .{ .way = way, .strip = tile_dim }));
        const B = layout.tensorView(bp, layout.zTile(tile_dim, k_total, .{ .way = way, .strip = tile_dim }));
        const C = layout.tensorView(cp, layout.rowMajor(tile_dim, tile_dim));

        while (@parallel(.{ .m = tile.divide(tile_dim, tile_dim), .n = tile.divide(tile_dim, tile_dim) })) {
            const acc = tile.regTile(ElemAcc, .{ tile_dim, tile_dim });
            tile.load(acc, tile.view(C, .{ .m, .n }));
            while (@serial(.{ .k = tile.divide(k_total, k_total) })) {
                tile.mopa(acc, tile.view(A, .{ .m, .k }), tile.view(B, .{ .n, .k }));
            }
            tile.store(tile.view(C, .{ .m, .n }), acc);
        }
        return;
    }

    const k_frag_elems = ik_max * way;
    const lhs_frag_bytes = tile_dim * k_frag_elems * @sizeOf(ElemA);
    const rhs_frag_bytes = tile_dim * k_frag_elems * @sizeOf(ElemB);
    const acc_frag_bytes = tile_elems * @sizeOf(ElemAcc);

    var im: i64 = 0;
    while (im < im_max) : (im += 1) {
        var in: i64 = 0;
        while (in < in_max) : (in += 1) {
            const cp: [*]ElemAcc = @ptrCast(acc_start + (im * in_max + in) * acc_frag_bytes);
            const C = layout.tensorView(cp, layout.rowMajor(tile_dim, tile_dim));
            while (@parallel(.{ .m = tile.divide(tile_dim, tile_dim), .n = tile.divide(tile_dim, tile_dim) })) {
                const acc = tile.regTile(ElemAcc, .{ tile_dim, tile_dim });
                tile.load(acc, tile.view(C, .{ .m, .n }));
                var ko: i64 = 0;
                while (ko < k_outer_64) : (ko += 1) {
                    const ap: [*]ElemA = @ptrCast(lhs_start + (ko * im_max + im) * lhs_frag_bytes);
                    const bp: [*]ElemB = @ptrCast(rhs_start + (ko * in_max + in) * rhs_frag_bytes);
                    const A = layout.tensorView(ap, layout.zTile(tile_dim, k_frag_elems, .{ .way = way, .strip = tile_dim }));
                    const B = layout.tensorView(bp, layout.zTile(tile_dim, k_frag_elems, .{ .way = way, .strip = tile_dim }));
                    while (@serial(.{ .k = tile.divide(k_frag_elems, k_frag_elems) })) {
                        tile.mopa(acc, tile.view(A, .{ .m, .k }), tile.view(B, .{ .n, .k }));
                    }
                }
                tile.store(tile.view(C, .{ .m, .n }), acc);
            }
        }
    }
}

export fn iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
    lhs_base: [*]u8,
    lhs_offset: i64,
    rhs_base: [*]u8,
    rhs_offset: i64,
    acc_base: [*]u8,
    acc_offset: i64,
    k_outer: i32,
    intrinsics_m: i32,
    intrinsics_n: i32,
    intrinsics_k: i32,
) void {
    ireeMmaSme2Impl(
        f32,
        f32,
        f32,
        lhs_base,
        lhs_offset,
        rhs_base,
        rhs_offset,
        acc_base,
        acc_offset,
        k_outer,
        intrinsics_m,
        intrinsics_n,
        intrinsics_k,
    );
}
