// Arm SME/SME2 low-level ZA single-instruction escape hatch.
// Unlike portable `std.tile.store(dst_mem, src_reg)`, every function in this module
// follows Arm SME receiver-first argument order: the ZA tile or slice handle is always
// the first parameter (including `store` and `st1`, where the ZA source precedes memory).
const Mask = @__zest_type(.mask);
const MemTile = @__zest_type(.mem_tile);

pub const Tile = @__zest_type(.za_tile);
pub const Slice = @__zest_type(.za_slice);

// Direct stdlib ZaTile constructor: ownership transfers to the caller's lexical `const` binding.
pub inline fn tile(comptime Elem: type, comptime tile_id: comptime_int) Tile {
    return @__zest_za_tile(Elem, tile_id);
}

pub inline fn zero(t: Tile) void {
    @__zest_za_zero(t);
}

pub inline fn load(t: Tile, tile_view: MemTile, orient: anytype) void {
    @__zest_za_load(t, tile_view, orient);
}

// Receiver-first: stores ZA tile `t` into `tile_view` along `orient` (`.horiz` or `.vert`).
pub inline fn store(t: Tile, tile_view: MemTile, orient: anytype) void {
    @__zest_za_store(t, tile_view, orient);
}

pub inline fn slice(t: Tile, orient: anytype, idx: i64) Slice {
    return @__zest_za_slice(t, orient, idx);
}

pub inline fn read(s: Slice, mask: Mask) @TypeOf(@__zest_za_read(s, mask)) {
    return @__zest_za_read(s, mask);
}

pub inline fn write(s: Slice, mask: Mask, v: anytype) void {
    @__zest_za_write(s, mask, v);
}

pub inline fn ld1(s: Slice, mask: Mask, ptr: anytype) void {
    @__zest_za_ld1(s, mask, ptr);
}

// Receiver-first: stores ZA slice `s` through `mask` to memory address `ptr`.
pub inline fn st1(s: Slice, mask: Mask, ptr: anytype) void {
    @__zest_za_st1(s, mask, ptr);
}

pub inline fn mopa(t: Tile, pn: Mask, pm: Mask, zn: anytype, zm: anytype) void {
    @__zest_za_mopa(t, pn, pm, zn, zm);
}

pub inline fn transpose(t: Tile, dst_tile: MemTile, src_tile: MemTile) void {
    @__zest_za_transpose(t, dst_tile, src_tile);
}
