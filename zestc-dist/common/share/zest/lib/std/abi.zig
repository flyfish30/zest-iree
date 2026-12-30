//! C ABI enumerations. Discriminants are `i32` and match `zest.h`.
//! Kernels compare these values with enum literals such as `.f32` and `.rhs_header`.

pub const Elem = enum(i32) {
    i8 = 0,
    u8 = 1,
    i16 = 2,
    u16 = 3,
    bf16 = 4,
    f32 = 5,
    f16 = 6,
    i32 = 7,
    u32 = 8,
    f64 = 9,
};

pub const ElemBias = enum(i32) {
    none = -1,
    i8 = 0,
    u8 = 1,
    i16 = 2,
    u16 = 3,
    bf16 = 4,
    f32 = 5,
    f16 = 6,
    i32 = 7,
    u32 = 8,
    f64 = 9,
};

pub const LhsOrder = enum(i32) {
    m_by_k = 0,
    k_by_m = 1,
};

pub const RhsOrder = enum(i32) {
    k_by_n = 0,
    n_by_k = 1,
};

pub const DstLayout = enum(i32) {
    row_major = 0,
    /// W=1 z-tile with the default 1·VL strip.
    z_tile = 1,
    /// W=1 z-tile with a 2·VL strip.
    z_tile_2vl = 2,
};

pub const BiasMode = enum(i32) {
    none = 0,
    external_n = 1,
    rhs_header = 2,
    external_m = 3,
    rhs_header_and_m = 4,
    external_mn = 5,
};

pub const Clamp = enum(i32) {
    off = 0,
    on = 1,
};

pub const ZaOrient = enum(i32) {
    horiz = 0,
    vert = 1,
};
