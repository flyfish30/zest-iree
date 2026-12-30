// Vector types, vector-length metadata, dimensional quantities, masks, and lane ops.
const builtin = @import("builtin");
const meta = @import("meta.zig");

pub const VLen = @__zest_type(.vlen);
pub const Mask = @__zest_type(.mask);

pub fn fixed(comptime Elem: type, comptime n: comptime_int) type {
    return @__zest_vec(@__zest_fixed_vlen(n), Elem);
}

pub fn scalable(comptime Elem: type) type {
    return @__zest_vec(@__zest_scalable_vlen(1), Elem);
}

pub fn scalableMul(comptime Elem: type, comptime len_mul: comptime_int) type {
    return switch (len_mul) {
        1, 2, 4, 8 => @__zest_vec(@__zest_scalable_vlen(len_mul), Elem),
        else => @compileError("scalableMul requires len_mul in {1, 2, 4, 8}"),
    };
}

pub fn scalableDiv(comptime Elem: type, comptime len_div: comptime_int) type {
    return switch (len_div) {
        1, 2, 4, 8 => @__zest_vec(@__zest_scalable_vlen(1, len_div), Elem),
        else => @compileError("scalableDiv requires len_div in {1, 2, 4, 8}"),
    };
}

pub fn auto(comptime Elem: type) type {
    return @__zest_vec(@__zest_auto_vlen(Elem), Elem);
}

pub fn Vec(comptime Elem: type, comptime vl: VLen) type {
    return @__zest_vec(vl, Elem);
}

pub fn getVLen(comptime VecT: type) VLen {
    return @typeInfo(VecT).vector.vlen;
}

pub fn sameLanes(comptime VecT: type, comptime NewElem: type) type {
    if (!meta.isVector(VecT)) @compileError("sameLanes expects a vector type");
    if (!(meta.isInt(NewElem) or meta.isFloat(NewElem))) {
        @compileError("sameLanes expects a scalar numeric element type");
    }
    return switch (getVLen(VecT)) {
        .fixed => |n| fixed(NewElem, n),
        .scalable => |s| sameLanesScalable(meta.elemType(VecT), s.len_mul, s.len_div, NewElem),
    };
}

fn sameLanesScalable(
    comptime OldElem: type,
    comptime old_mul: comptime_int,
    comptime old_div: comptime_int,
    comptime NewElem: type,
) type {
    const old_bits = @bitSizeOf(OldElem);
    const new_bits = @bitSizeOf(NewElem);
    const num = old_mul * new_bits;
    const den = old_div * old_bits;
    if (num == den) {
        return scalable(NewElem);
    }
    if (num > den) {
        if (builtin.target.isa_arch != .riscv64) {
            @compileError("sameLanes cannot widen scalable vectors beyond 1 register on non-RVV targets");
        }
        if (num % den != 0) {
            @compileError("sameLanes cannot preserve scalable lane count for this element width pair");
        }
        return switch (num / den) {
            2, 4, 8 => |m| scalableMul(NewElem, m),
            else => @compileError("sameLanes cannot preserve scalable lane count for this element width pair"),
        };
    }
    if (den % num != 0) {
        @compileError("sameLanes cannot preserve scalable lane count for this element width pair");
    }
    const div = den / num;
    const granule_bits: comptime_int = builtin.vscaleGranuleBytes() * 8;
    if (new_bits * div > granule_bits or granule_bits % (new_bits * div) != 0) {
        @compileError("sameLanes cannot preserve scalable lane count for this element width pair");
    }
    return switch (div) {
        2, 4, 8 => |d| scalableDiv(NewElem, d),
        else => @compileError("sameLanes cannot preserve scalable lane count for this element width pair"),
    };
}

pub inline fn lanes(comptime VecT: type) i64 {
    return @__zest_lane_count(meta.elemType(VecT), getVLen(VecT));
}

pub inline fn asLanes(comptime Elem: type, count: anytype) i64 {
    return @__zest_unit_lanes(Elem, count);
}

pub inline fn splat(comptime VecT: type, scalar: anytype) VecT {
    return @__zest_splat(VecT, @as(meta.elemType(VecT), scalar));
}

pub inline fn zero(comptime VecT: type) VecT {
    return splat(VecT, 0);
}

pub inline fn fromTuple(comptime VecT: type, comptime elems: anytype) VecT {
    return @__zest_vec_const(VecT, elems);
}

pub inline fn maskFromTuple(comptime VecT: type, comptime bits: anytype) Mask {
    return @__zest_mask_const(VecT, bits);
}

/// Single-source-of-truth scalar coercion partial order (Zig safe widening).
/// Reflexive on numeric scalars, antisymmetric, and transitive; `f16` and `bf16`
/// never coerce to each other.
pub fn canCoerceScalar(comptime Src: type, comptime Dst: type) bool {
    if (Src == Dst) return meta.isNumericScalar(Src);
    return switch (@typeInfo(Src)) {
        .comptime_int => switch (@typeInfo(Dst)) {
            .comptime_float, .int, .float => true,
            else => false,
        },
        .comptime_float => switch (@typeInfo(Dst)) {
            .float => true,
            else => false,
        },
        .int => |s| switch (@typeInfo(Dst)) {
            .int => |d| switch (s.signedness) {
                .signed => d.signedness == .signed and d.bits >= s.bits,
                .unsigned => switch (d.signedness) {
                    .unsigned => d.bits >= s.bits,
                    .signed => d.bits > s.bits,
                },
            },
            else => false,
        },
        .float => switch (Src) {
            f16, bf16 => Dst == f32 or Dst == f64,
            f32 => Dst == f64,
            else => false,
        },
        else => false,
    };
}

/// Returns true iff a value of type `Src` can coerce (or scalar-broadcast) into `Dst`.
/// Different vector types never coerce implicitly.
pub fn canCoerce(comptime Src: type, comptime Dst: type) bool {
    if (Src == Dst) return true;
    if (!meta.isNumericType(Src) or !meta.isNumericType(Dst)) return false;
    return switch (@typeInfo(Dst)) {
        .vector => |dv| switch (@typeInfo(Src)) {
            .vector => false,
            else => canCoerceScalar(Src, dv.child),
        },
        else => switch (@typeInfo(Src)) {
            .vector => false,
            else => canCoerceScalar(Src, Dst),
        },
    };
}

/// Peer Type Resolution (with scalar-to-vector broadcast) for two operands.
/// Always symmetric: `PeerType(A, B) == PeerType(B, A)`.
pub fn PeerType(comptime A: type, comptime B: type) type {
    if (canCoerce(A, A) and canCoerce(B, A)) return A;
    if (canCoerce(A, B) and canCoerce(B, B)) return B;
    @compileError("std.vec.PeerType: incompatible operand types");
}

/// Order-independent Peer Type Resolution for three operands.
/// Succeeds iff one candidate in `{A, B, C}` legally accepts all three operands.
pub fn PeerType3(comptime A: type, comptime B: type, comptime C: type) type {
    if (canCoerce(A, A) and canCoerce(B, A) and canCoerce(C, A)) return A;
    if (canCoerce(A, B) and canCoerce(B, B) and canCoerce(C, B)) return B;
    if (canCoerce(A, C) and canCoerce(B, C) and canCoerce(C, C)) return C;
    @compileError("std.vec.PeerType3: incompatible operand types");
}

/// Coerces `x` to target type `T` (widening scalar and/or splatting to vector).
pub inline fn coerceTo(comptime T: type, x: anytype) T {
    const Src = @TypeOf(x);
    if (!canCoerce(Src, T)) {
        @compileError("std.vec.coerceTo: operand cannot coerce to target type");
    }
    if (Src == T) return x;
    return switch (@typeInfo(T)) {
        .vector => |v| splat(T, @as(v.child, x)),
        else => @as(T, x),
    };
}

pub inline fn select(mask: anytype, a: anytype, b: anytype) PeerType(@TypeOf(a), @TypeOf(b)) {
    const T = PeerType(@TypeOf(a), @TypeOf(b));
    return @__zest_select(mask, coerceTo(T, a), coerceTo(T, b));
}

pub inline fn extractLane(v: anytype, idx: i64) meta.elemType(@TypeOf(v)) {
    return @__zest_extract_lane(v, idx);
}

pub inline fn maskAll(comptime val: bool) Mask {
    return @__zest_mask_all(val);
}

pub inline fn maskRange(start: i64, end: i64) Mask {
    return @__zest_mask_range(start, end);
}

pub inline fn slidePrev(prev: anytype, cur: anytype, comptime k: comptime_int) @TypeOf(cur) {
    return @__zest_vec_slide_prev(prev, cur, k);
}

pub inline fn slideNext(cur: anytype, next: anytype, comptime k: comptime_int) @TypeOf(cur) {
    return @__zest_vec_slide_next(cur, next, k);
}

pub fn WidePair(comptime VecT: type, comptime DstElem: type) type {
    return @__zest_wide_pair(VecT, DstElem);
}

pub inline fn widenPair(v: anytype, comptime DstElem: type) WidePair(@TypeOf(v), DstElem) {
    return @__zest_vec_widen_pair(v, DstElem);
}

pub inline fn narrowPairShiftSat(pair: anytype, comptime DstElem: type, comptime shift: comptime_int, comptime opts: anytype) @TypeOf(@__zest_vec_narrow_shift_sat(pair, DstElem, shift, opts)) {
    return @__zest_vec_narrow_shift_sat(pair, DstElem, shift, opts);
}

pub inline fn reduce(comptime op: anytype, v: anytype) meta.elemType(@TypeOf(v)) {
    return @__zest_vec_reduce(op, v);
}
