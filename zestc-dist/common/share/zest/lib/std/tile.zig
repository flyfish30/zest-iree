// Unified Tile model: loop-axis partitioning, MemTile views, RegTile ownership, and tile ops.
const layout = @import("layout.zig");
const vec = @import("vec.zig");

pub const AxisDomain = @__zest_type(.axis_domain);
pub const MemTile = @__zest_type(.mem_tile);
pub const RegTile = @__zest_type(.reg_tile);

pub inline fn divide(extent: i64, step: i64) AxisDomain {
    return @__zest_tile_divide(extent, step);
}

pub inline fn subDivide(sub_step: i64) AxisDomain {
    return @__zest_tile_sub_divide(sub_step);
}

pub inline fn workDivide(extent: i64, step: i64, worker_id: i64) AxisDomain {
    return @__zest_work_divide(extent, step, worker_id);
}

pub inline fn origin(axis: anytype) i64 {
    return @__zest_origin(axis);
}

pub inline fn mask(comptime VecT: type, axis: anytype) vec.Mask {
    return @__zest_tile_mask(VecT, axis);
}

pub inline fn view(tensor: layout.TensorView, axes: anytype) MemTile {
    return @__zest_tile_view(tensor, axes);
}

// Direct stdlib RegTile constructor: ownership transfers to the caller's lexical `const` binding.
pub inline fn regTile(comptime Elem: type, shape_or_layout: anytype) RegTile {
    return @__zest_reg_tile(Elem, shape_or_layout);
}

pub inline fn zero(t: anytype) void {
    @__zest_tile_zero(t);
}

pub inline fn load(dst_reg: RegTile, src_mem: MemTile) void {
    @__zest_tile_load(dst_reg, src_mem);
}

pub inline fn loadOriented(dst_reg: RegTile, src_mem: MemTile, orient: anytype) void {
    @__zest_tile_load(dst_reg, src_mem, orient);
}

pub inline fn loadVec(comptime VecT: type, src_mem_1d: MemTile) VecT {
    return @__zest_tile_load(VecT, src_mem_1d);
}

pub inline fn store(dst_mem: MemTile, src_reg: RegTile) void {
    @__zest_tile_store(dst_mem, src_reg);
}

pub inline fn storeOriented(dst_mem: MemTile, src_reg: RegTile, orient: anytype) void {
    @__zest_tile_store(dst_mem, src_reg, orient);
}

pub inline fn storeVec(dst_mem_1d: MemTile, val: anytype) void {
    @__zest_tile_store(dst_mem_1d, val);
}

pub inline fn reshape(dst_mem: MemTile, src_mem: MemTile) void {
    @__zest_tile_reshape(dst_mem, src_mem);
}

pub inline fn packHeader(dst_panel: MemTile, src_bias_1d: MemTile) void {
    @__zest_tile_pack_header(dst_panel, src_bias_1d);
}

pub inline fn loadHeaderVec(comptime VecT: type, panel: MemTile) VecT {
    return @__zest_tile_load_header_vec(VecT, panel);
}

pub inline fn mopa(acc: anytype, a_tile: anytype, b_tile: anytype) void {
    @__zest_tile_mopa(acc, a_tile, b_tile);
}

pub inline fn addCols(acc_reg: RegTile, bias_cols: MemTile) void {
    @__zest_tile_add_cols(acc_reg, bias_cols);
}

pub inline fn addHeaderCols(acc_reg: RegTile, panel: MemTile) void {
    @__zest_tile_add_header_cols(acc_reg, panel);
}

pub inline fn addRows(acc_reg: RegTile, bias_rows: MemTile) void {
    @__zest_tile_add_rows(acc_reg, bias_rows);
}

pub inline fn clamp(acc_reg: RegTile, lo: anytype, hi: anytype) void {
    @__zest_tile_clamp(acc_reg, lo, hi);
}

pub inline fn mma(acc_reg: RegTile, a_reg: RegTile, b_reg: RegTile) void {
    @__zest_tile_mma(acc_reg, a_reg, b_reg);
}
