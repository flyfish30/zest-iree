// Contiguous vector memory loads/stores, masked forms, and byte-count units.
const vec = @import("vec.zig");

pub inline fn load(comptime VecT: type, ptr: anytype) VecT {
    return @__zest_mem_load(VecT, ptr);
}

pub inline fn loadMasked(comptime VecT: type, mask: vec.Mask, ptr: anytype) VecT {
    return @__zest_mem_load(VecT, mask, ptr);
}

pub inline fn loadMaskedPassthru(comptime VecT: type, mask: vec.Mask, ptr: anytype, passthru: VecT) VecT {
    return @__zest_mem_load(VecT, mask, ptr, passthru);
}

pub inline fn store(ptr: anytype, val: anytype) void {
    @__zest_mem_store(ptr, val);
}

pub inline fn storeMasked(mask: vec.Mask, ptr: anytype, val: anytype) void {
    @__zest_mem_store(mask, ptr, val);
}

// Tags a dimensionless integer with the `bytes` quantity for SymExpr arithmetic.
pub inline fn asBytesCount(count: anytype) i64 {
    return @__zest_unit_bytes(count);
}

pub inline fn loadDeinterleave(comptime C: comptime_int, comptime VecT: type, ptr: anytype) @TypeOf(@as([C]VecT, undefined)) {
    return @__zest_load_deinterleave(C, VecT, ptr);
}

pub inline fn loadDeinterleaveMasked(comptime C: comptime_int, comptime VecT: type, mask: vec.Mask, ptr: anytype) @TypeOf(@as([C]VecT, undefined)) {
    return @__zest_load_deinterleave(C, VecT, mask, ptr);
}

pub inline fn storeInterleave(comptime C: comptime_int, ptr: anytype, vecs: anytype) void {
    @__zest_store_interleave(C, ptr, vecs);
}

pub inline fn storeInterleaveMasked(comptime C: comptime_int, mask: vec.Mask, ptr: anytype, vecs: anytype) void {
    @__zest_store_interleave(C, mask, ptr, vecs);
}
