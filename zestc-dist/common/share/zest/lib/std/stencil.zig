// Explicit stencil helpers: carry-over line buffers and border row remapping.
const builtin = @import("builtin");

pub const BorderMode = enum(u8) {
    none,
    replicate,
    reflect_101,
    reflect,
    zero,
};

pub const CarryBuffer = @__zest_type(.carry_buffer);

pub inline fn carryBuffer(comptime Elem: type, comptime lines: comptime_int, ptr: anytype) CarryBuffer {
    return @__zest_carry_buffer(Elem, lines, ptr);
}

/// Map a possibly out-of-range row index onto `[0, height)` using `border`.
pub inline fn borderRowIdx(y: i64, height: i64, comptime border: BorderMode) i64 {
    return @__zest_border_row_idx(y, height, border);
}

pub inline fn loadVec(buf: CarryBuffer, slot: i64, x: i64, comptime VecT: type) VecT {
    return @__zest_carry_load(buf, slot, x, VecT);
}

pub inline fn storeVec(buf: CarryBuffer, slot: i64, x: i64, v: anytype) void {
    @__zest_carry_store(buf, slot, x, v);
}
