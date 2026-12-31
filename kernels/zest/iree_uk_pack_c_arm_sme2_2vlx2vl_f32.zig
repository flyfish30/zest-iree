// IREE SME2 f32 pack for C: [rows, cols] -> [ceil(rows/2VL), ceil(cols/2VL), 2VL, 2VL].
// Partial tiles are zero-padded. Runs in streaming mode without ZA.
// Offsets and strides are in elements.

const std = @import("std");
const vec = std.vec;
const mem = std.mem;
const math = std.math;

export fn iree_uk_pack_c_arm_sme2_2vlx2vl_f32(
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
            const s = src + m * src_stride0 + n;
            const d = dst + (m / td) * dst_stride0 + (n / td) * td * td;
            if (cols - n >= td) {
                var r: i64 = 0;
                while (r < rm) : (r += 1) {
                    mem.store(d + r * td, mem.load(V, s + r * src_stride0));
                }
            } else {
                const mask = vec.maskRange(0, cols - n);
                var r: i64 = 0;
                while (r < rm) : (r += 1) {
                    mem.store(d + r * td, mem.loadMaskedPassthru(V, mask, s + r * src_stride0, vec.zero(V)));
                }
            }
            var p: i64 = rm;
            while (p < td) : (p += 1) {
                mem.store(d + p * td, vec.zero(V));
            }
        }
    }
}
