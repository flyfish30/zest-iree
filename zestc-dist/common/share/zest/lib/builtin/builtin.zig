// Target snapshot, capability predicates, and callconv presets.
// `target` is the compiler snapshot. Namespace structs cannot carry fields yet,
// so VectorModel and the other snapshot types are not redeclared here.
pub const target = @__zest_target_info();

pub fn hasZa() bool {
    return target.reg_tile_pool == .sme_za;
}

pub fn hasRegTile() bool {
    return target.reg_tile_pool != .none;
}

pub fn hasHmx() bool {
    return target.reg_tile_pool == .hexagon_hmx;
}

pub fn hasHvx() bool {
    return target.has_hvx;
}

pub fn hasAmx() bool {
    return target.reg_tile_pool == .x86_amx;
}

pub fn hasRvvVme() bool {
    return target.reg_tile_pool == .rvv_vme;
}

pub fn hasRvvAme() bool {
    return target.reg_tile_pool == .rvv_ame;
}

pub fn hasRvvIme() bool {
    return target.reg_tile_pool == .rvv_ime;
}

pub fn isScalableVec() bool {
    return target.vector_model == .vscale;
}

pub fn isFixedVec() bool {
    return target.vector_model == .fixed;
}

pub fn requiresStreaming() bool {
    return target.streaming;
}

pub fn hasNativeMaskedMem() bool {
    return target.masked_mem_native;
}

pub fn l1dBytes() comptime_int {
    return target.l1d_bytes;
}

pub fn fixedVecBits() comptime_int {
    return target.fixed_vector_bits;
}

pub fn vscaleGranuleBytes() comptime_int {
    return target.vscale_granule_bytes;
}

pub const abi = struct {
    pub const c_za = .{
        .interface_sm = .compatible,
        .body_sm = .locally_streaming,
        .za = .new,
        .zt0 = .none,
    };
    pub const c_ssve = .{
        .interface_sm = .compatible,
        .body_sm = .locally_streaming,
        .za = .preserves,
        .zt0 = .none,
    };
    pub const share_za_inout = .{
        .interface_sm = .streaming,
        .body_sm = .inherit,
        .za = .inout,
        .zt0 = .none,
    };
    pub const share_za_in = .{
        .interface_sm = .streaming,
        .body_sm = .inherit,
        .za = .in,
        .zt0 = .none,
    };
    pub const share_za_out = .{
        .interface_sm = .streaming,
        .body_sm = .inherit,
        .za = .out,
        .zt0 = .none,
    };
    pub const preserves_za = .{
        .interface_sm = .streaming,
        .body_sm = .inherit,
        .za = .preserves,
        .zt0 = .none,
    };
    pub const private_za = .{
        .interface_sm = .streaming,
        .body_sm = .inherit,
        .za = .new,
        .zt0 = .none,
    };
};

// A compile-time false condition is the value `assumption_failed`. A runtime condition lowers to `llvm.assume`.
pub inline fn assume(cond: bool) void {
    @__zest_assume(cond);
}
