// Layout descriptors and tensor views.
pub const Layout = @__zest_type(.layout);
pub const TensorView = @__zest_type(.tensor_view);

pub inline fn rowMajor(rows: i64, cols: i64) Layout {
    return @__zest_layout_row_major(rows, cols);
}

pub inline fn rowMajor1D(len: i64) Layout {
    return @__zest_layout_row_major(len);
}

pub inline fn rowMajorStrided(rows: i64, cols: i64, row_stride: i64) Layout {
    return @__zest_layout_row_major(rows, cols, row_stride);
}

pub inline fn colMajor(rows: i64, cols: i64) Layout {
    return @__zest_layout_col_major(rows, cols);
}

pub inline fn axisOrder(shape: anytype, order: anytype) Layout {
    return @__zest_layout_axis_order(shape, order);
}

pub inline fn zTile(strip_extent: i64, step_extent: i64, opts: anytype) Layout {
    return @__zest_layout_z_tile(strip_extent, step_extent, opts);
}

pub inline fn tensorView(ptr: anytype, layout_desc: Layout) TensorView {
    return @__zest_tensor_view(ptr, layout_desc);
}

/// Computes single-stage stencil halo radius `(kernel_size - 1) / 2` for an odd window size.
pub fn haloRadius(comptime kernel_size: comptime_int) comptime_int {
    if (kernel_size < 1 or (kernel_size % 2) == 0) {
        @compileError("std.layout.haloRadius requires a positive odd kernel size");
    }
    return (kernel_size - 1) / 2;
}

/// Computes rolling line-buffer ring depth: smallest power of two `>= kernel_h + step_y - 1`.
pub fn ringDepth(comptime kernel_h: comptime_int, comptime step_y: comptime_int) comptime_int {
    if (kernel_h < 1 or (kernel_h % 2) == 0) {
        @compileError("std.layout.ringDepth requires a positive odd kernel height");
    }
    if (step_y < 1) {
        @compileError("std.layout.ringDepth requires a positive vertical micro-step");
    }
    const min_depth = kernel_h + step_y - 1;
    if (min_depth <= 1) return 1;
    if (min_depth <= 2) return 2;
    if (min_depth <= 4) return 4;
    if (min_depth <= 8) return 8;
    if (min_depth <= 16) return 16;
    if (min_depth <= 32) return 32;
    if (min_depth <= 64) return 64;
    if (min_depth <= 128) return 128;
    @compileError("std.layout.ringDepth exceeds supported rolling line-buffer depth (128)");
}

/// Computes horizontal apron load width `tile_w + 2 * halo_x` in elements.
pub fn apronElems(comptime tile_w: comptime_int, comptime halo_x: comptime_int) comptime_int {
    if (tile_w <= 0 or halo_x < 0) {
        @compileError("std.layout.apronElems requires positive tile width and non-negative halo");
    }
    return tile_w + 2 * halo_x;
}

/// Checks that fused stencil halo recomputation overhead stays within `max_overhead_pct` percent.
pub fn checkStencilRedundancy(
    comptime tile_h: comptime_int,
    comptime tile_w: comptime_int,
    comptime total_halo_y: comptime_int,
    comptime total_halo_x: comptime_int,
    comptime max_overhead_pct: comptime_int,
) void {
    if (tile_h <= 0 or tile_w <= 0) {
        @compileError("std.layout.checkStencilRedundancy requires positive tile dimensions");
    }
    const out_area = tile_h * tile_w;
    const in_area = (tile_h + 2 * total_halo_y) * (tile_w + 2 * total_halo_x);
    if (in_area * 100 > out_area * max_overhead_pct) {
        @compileError("stencil tile halo recomputation overhead exceeds configured threshold");
    }
}
