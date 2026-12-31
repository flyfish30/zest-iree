// IREE SME2 f32 unpack: [ceil(rows/2VL), ceil(cols/2VL), 2VL, 2VL] -> [rows, cols].
// Runs in streaming mode with predicated vector copies and does not use ZA.
// Offsets and strides are in elements.

const std = @import("std");
const vec = std.vec;
const mem = std.mem;
const math = std.math;

export fn iree_uk_unpack_arm_sme2_2vlx2vl_f32(
    src_base: [*]u8,
    src_offset: i64,
    src_stride0: i64,
    dst_base: [*]u8,
    dst_offset: i64,
    dst_stride0: i64,
    rows: i64,
    cols: i64,
) callconv(.{ .zest = std.builtin.abi.c_ssve }) void {
    if (rows <= 0 or cols <= 0) return;
    const V = vec.scalableMul(f32, 2);
    const td = vec.lanes(V);
    const src: [*]f32 = @ptrCast(src_base + src_offset * 4);
    const dst: [*]f32 = @ptrCast(dst_base + dst_offset * 4);

    var m: i64 = 0;
    while (m < rows) : (m += td) {
        const rm = math.min(rows - m, td);
        var n: i64 = 0;
        while (n < cols) : (n += td) {
            const s = src + (m / td) * src_stride0 + (n / td) * td * td;
            const d = dst + m * dst_stride0 + n;
            if (cols - n >= td) {
                var r: i64 = 0;
                while (r < rm) : (r += 1) {
                    mem.store(d + r * dst_stride0, mem.load(V, s + r * td));
                }
            } else {
                const mask = vec.maskRange(0, cols - n);
                var r: i64 = 0;
                while (r < rm) : (r += 1) {
                    mem.storeMasked(mask, d + r * dst_stride0, mem.load(V, s + r * td));
                }
            }
        }
    }
}
