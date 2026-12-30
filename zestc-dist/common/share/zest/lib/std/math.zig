// Polymorphic scalar and vector math helpers plus integer tiling geometry.
const builtin = @import("builtin");
const meta = @import("meta.zig");
const vec = @import("vec.zig");

// Explicit typed fused multiply-add matching Zig's `std.math.mulAdd(T, a, b, c)`.
pub inline fn mulAdd(comptime T: type, a: T, b: T, c: T) T {
    return @__zest_mul_add(T, a, b, c);
}

/// Widening dot-accumulate. `quad_a` is the K-group broadcast operand and `vec_b` is the
/// panel vector. `way = @sizeOf(Acc) / @sizeOf(Src)` source lanes reduce into each accumulator lane.
pub inline fn wideningMac(acc: anytype, vec_b: anytype, quad_a: anytype) @TypeOf(acc) {
    return @__zest_widening_mac(acc, vec_b, quad_a);
}

pub inline fn fma(a: anytype, b: anytype, c: anytype) vec.PeerType3(@TypeOf(a), @TypeOf(b), @TypeOf(c)) {
    const T = vec.PeerType3(@TypeOf(a), @TypeOf(b), @TypeOf(c));
    if (T == comptime_int or T == comptime_float) {
        return @__zest_mul_add(@as(T, a), @as(T, b), @as(T, c));
    }
    if (meta.isVector(T)) {
        const E = meta.elemType(T);
        if (!(meta.isInt(E) or meta.isFloat(E))) {
            @compileError("fma expects a numeric scalar or vector");
        }
        return @__zest_mul_add(vec.coerceTo(T, a), vec.coerceTo(T, b), vec.coerceTo(T, c));
    }
    if (!(meta.isInt(T) or meta.isFloat(T))) {
        @compileError("fma expects a numeric scalar or vector");
    }
    return @__zest_mul_add(@as(T, a), @as(T, b), @as(T, c));
}

pub inline fn min(a: anytype, b: anytype) vec.PeerType(@TypeOf(a), @TypeOf(b)) {
    const T = vec.PeerType(@TypeOf(a), @TypeOf(b));
    if (T == comptime_int or T == comptime_float) {
        return @__zest_min(@as(T, a), @as(T, b));
    }
    if (meta.isVector(T)) {
        const E = meta.elemType(T);
        if (!(meta.isInt(E) or meta.isFloat(E))) {
            @compileError("min expects a numeric scalar or vector");
        }
        return @__zest_min(vec.coerceTo(T, a), vec.coerceTo(T, b));
    }
    if (!(meta.isInt(T) or meta.isFloat(T))) {
        @compileError("min expects a numeric scalar or vector");
    }
    return @__zest_min(@as(T, a), @as(T, b));
}

pub inline fn max(a: anytype, b: anytype) vec.PeerType(@TypeOf(a), @TypeOf(b)) {
    const T = vec.PeerType(@TypeOf(a), @TypeOf(b));
    if (T == comptime_int or T == comptime_float) {
        return @__zest_max(@as(T, a), @as(T, b));
    }
    if (meta.isVector(T)) {
        const E = meta.elemType(T);
        if (!(meta.isInt(E) or meta.isFloat(E))) {
            @compileError("max expects a numeric scalar or vector");
        }
        return @__zest_max(vec.coerceTo(T, a), vec.coerceTo(T, b));
    }
    if (!(meta.isInt(T) or meta.isFloat(T))) {
        @compileError("max expects a numeric scalar or vector");
    }
    return @__zest_max(@as(T, a), @as(T, b));
}

// Precondition: lo <= hi.
pub inline fn clamp(x: anytype, lo: anytype, hi: anytype) vec.PeerType3(@TypeOf(x), @TypeOf(lo), @TypeOf(hi)) {
    const T = vec.PeerType3(@TypeOf(x), @TypeOf(lo), @TypeOf(hi));
    return min(max(vec.coerceTo(T, x), vec.coerceTo(T, lo)), vec.coerceTo(T, hi));
}

pub inline fn abs(x: anytype) @TypeOf(x) {
    const T = @TypeOf(x);
    if (T == comptime_int or T == comptime_float) {
        return @__zest_abs(@as(T, x));
    }
    if (meta.isVector(T)) {
        const E = meta.elemType(T);
        if (!(meta.isInt(E) or meta.isFloat(E))) {
            @compileError("abs expects a numeric scalar or vector");
        }
        if (meta.isUnsignedInt(E)) return x;
        return @__zest_abs(x);
    }
    if (!(meta.isInt(T) or meta.isFloat(T))) {
        @compileError("abs expects a numeric scalar or vector");
    }
    if (meta.isUnsignedInt(T)) return x;
    return @__zest_abs(x);
}

pub inline fn relu(v: anytype) @TypeOf(v) {
    const T = @TypeOf(v);
    if (T == comptime_int) {
        return max(v, 0);
    }
    if (T == comptime_float) {
        return max(v, 0.0);
    }
    if (meta.isVector(T)) {
        const E = meta.elemType(T);
        if (!(meta.isInt(E) or meta.isFloat(E))) {
            @compileError("relu expects a numeric scalar or vector");
        }
        if (meta.isUnsignedInt(E)) return v;
        return max(v, vec.zero(T));
    }
    if (!(meta.isInt(T) or meta.isFloat(T))) {
        @compileError("relu expects a numeric scalar or vector");
    }
    if (meta.isUnsignedInt(T)) return v;
    return max(v, @as(T, 0));
}

pub inline fn sqrt(x: anytype) @TypeOf(x) {
    const T = @TypeOf(x);
    if (T == comptime_float) return @__zest_sqrt(x);
    if (meta.isVector(T)) {
        if (!meta.isFloat(meta.elemType(T))) {
            @compileError("sqrt expects a floating-point scalar or vector");
        }
        return @__zest_sqrt(x);
    }
    if (!meta.isFloat(T)) {
        @compileError("sqrt expects a floating-point scalar or vector");
    }
    return @__zest_sqrt(x);
}

pub inline fn floor(x: anytype) @TypeOf(x) {
    const T = @TypeOf(x);
    if (T == comptime_float) return @__zest_floor(x);
    if (meta.isVector(T)) {
        if (!meta.isFloat(meta.elemType(T))) {
            @compileError("floor expects a floating-point scalar or vector");
        }
        return @__zest_floor(x);
    }
    if (!meta.isFloat(T)) {
        @compileError("floor expects a floating-point scalar or vector");
    }
    return @__zest_floor(x);
}

pub inline fn ceil(x: anytype) @TypeOf(x) {
    const T = @TypeOf(x);
    if (T == comptime_float) return @__zest_ceil(x);
    if (meta.isVector(T)) {
        if (!meta.isFloat(meta.elemType(T))) {
            @compileError("ceil expects a floating-point scalar or vector");
        }
        return @__zest_ceil(x);
    }
    if (!meta.isFloat(T)) {
        @compileError("ceil expects a floating-point scalar or vector");
    }
    return @__zest_ceil(x);
}

pub inline fn trunc(x: anytype) @TypeOf(x) {
    const T = @TypeOf(x);
    if (T == comptime_float) return @__zest_trunc(x);
    if (meta.isVector(T)) {
        if (!meta.isFloat(meta.elemType(T))) {
            @compileError("trunc expects a floating-point scalar or vector");
        }
        return @__zest_trunc(x);
    }
    if (!meta.isFloat(T)) {
        @compileError("trunc expects a floating-point scalar or vector");
    }
    return @__zest_trunc(x);
}

pub inline fn round(x: anytype) @TypeOf(x) {
    const T = @TypeOf(x);
    if (T == comptime_float) return @__zest_round(x);
    if (meta.isVector(T)) {
        if (!meta.isFloat(meta.elemType(T))) {
            @compileError("round expects a floating-point scalar or vector");
        }
        return @__zest_round(x);
    }
    if (!meta.isFloat(T)) {
        @compileError("round expects a floating-point scalar or vector");
    }
    return @__zest_round(x);
}

pub inline fn roundEven(x: anytype) @TypeOf(x) {
    const T = @TypeOf(x);
    if (T == comptime_float) return @__zest_round_even(x);
    if (meta.isVector(T)) {
        if (!meta.isFloat(meta.elemType(T))) {
            @compileError("roundEven expects a floating-point scalar or vector");
        }
        return @__zest_round_even(x);
    }
    if (!meta.isFloat(T)) {
        @compileError("roundEven expects a floating-point scalar or vector");
    }
    return @__zest_round_even(x);
}

pub inline fn copysign(mag: anytype, sgn: anytype) vec.PeerType(@TypeOf(mag), @TypeOf(sgn)) {
    const T = vec.PeerType(@TypeOf(mag), @TypeOf(sgn));
    if (T == comptime_float) {
        return @__zest_copysign(@as(T, mag), @as(T, sgn));
    }
    if (meta.isVector(T)) {
        if (!meta.isFloat(meta.elemType(T))) {
            @compileError("copysign expects floating-point scalar or vector operands");
        }
        return @__zest_copysign(vec.coerceTo(T, mag), vec.coerceTo(T, sgn));
    }
    if (!meta.isFloat(T)) {
        @compileError("copysign expects floating-point scalar or vector operands");
    }
    return @__zest_copysign(@as(T, mag), @as(T, sgn));
}

pub inline fn lerp(a: anytype, b: anytype, t: anytype) vec.PeerType3(@TypeOf(a), @TypeOf(b), @TypeOf(t)) {
    const T = vec.PeerType3(@TypeOf(a), @TypeOf(b), @TypeOf(t));
    if (T == comptime_float) {
        return fma(b - a, t, a);
    }
    if (meta.isVector(T)) {
        if (!meta.isFloat(meta.elemType(T))) {
            @compileError("lerp expects floating-point scalar or vector operands");
        }
        const va = vec.coerceTo(T, a);
        const vb = vec.coerceTo(T, b);
        const vt = vec.coerceTo(T, t);
        return fma(vb - va, vt, va);
    }
    if (!meta.isFloat(T)) {
        @compileError("lerp expects floating-point scalar or vector operands");
    }
    const sa = @as(T, a);
    const sb = @as(T, b);
    const st = @as(T, t);
    return fma(sb - sa, st, sa);
}

pub inline fn sign(x: anytype) @TypeOf(x) {
    const T = @TypeOf(x);
    if (T == comptime_int) {
        return if (x > 0) 1 else if (x < 0) -1 else 0;
    }
    if (T == comptime_float) {
        return if (x > 0.0) 1.0 else if (x < 0.0) -1.0 else 0.0;
    }
    if (meta.isVector(T)) {
        const E = meta.elemType(T);
        if (!(meta.isInt(E) or meta.isFloat(E))) {
            @compileError("sign expects a numeric scalar or vector");
        }
        const z = vec.zero(T);
        const pos = vec.splat(T, 1);
        if (meta.isUnsignedInt(E)) {
            return vec.select(x > z, pos, z);
        }
        const neg = vec.splat(T, -1);
        return vec.select(x > z, pos, vec.select(x < z, neg, z));
    }
    if (!(meta.isInt(T) or meta.isFloat(T))) {
        @compileError("sign expects a numeric scalar or vector");
    }
    const z = @as(T, 0);
    const pos = @as(T, 1);
    if (meta.isUnsignedInt(T)) {
        return vec.select(x > z, pos, z);
    }
    const neg = @as(T, -1);
    return vec.select(x > z, pos, vec.select(x < z, neg, z));
}

fn numericPeerOk(comptime T: type) bool {
    if (T == comptime_int or T == comptime_float) return true;
    if (meta.isVector(T)) {
        const E = meta.elemType(T);
        return meta.isInt(E) or meta.isFloat(E);
    }
    return meta.isInt(T) or meta.isFloat(T);
}

/// Truncating remainder. Same as `a % b`.
/// Signed results follow the dividend; unsigned matches `mod`.
pub inline fn rem(a: anytype, b: anytype) vec.PeerType(@TypeOf(a), @TypeOf(b)) {
    const T = vec.PeerType(@TypeOf(a), @TypeOf(b));
    if (!numericPeerOk(T)) {
        @compileError("rem expects an integer or floating-point scalar or vector");
    }
    if (T == comptime_int or T == comptime_float) {
        return @__zest_rem(@as(T, a), @as(T, b));
    }
    if (meta.isVector(T)) {
        return @__zest_rem(vec.coerceTo(T, a), vec.coerceTo(T, b));
    }
    return @__zest_rem(@as(T, a), @as(T, b));
}

/// Floored modulus. Pairs with `divFloor`.
/// Signed results follow the divisor; unsigned matches `rem`.
pub inline fn mod(a: anytype, b: anytype) vec.PeerType(@TypeOf(a), @TypeOf(b)) {
    const T = vec.PeerType(@TypeOf(a), @TypeOf(b));
    if (!numericPeerOk(T)) {
        @compileError("mod expects an integer or floating-point scalar or vector");
    }
    if (T == comptime_int or T == comptime_float) {
        return @__zest_mod(@as(T, a), @as(T, b));
    }
    if (meta.isVector(T)) {
        return @__zest_mod(vec.coerceTo(T, a), vec.coerceTo(T, b));
    }
    return @__zest_mod(@as(T, a), @as(T, b));
}

/// Floored division. Rounds toward negative infinity. Pairs with `mod`.
pub inline fn divFloor(a: anytype, b: anytype) vec.PeerType(@TypeOf(a), @TypeOf(b)) {
    const T = vec.PeerType(@TypeOf(a), @TypeOf(b));
    if (!numericPeerOk(T)) {
        @compileError("divFloor expects an integer or floating-point scalar or vector");
    }
    if (T == comptime_int or T == comptime_float) {
        return @__zest_div_floor(@as(T, a), @as(T, b));
    }
    if (meta.isVector(T)) {
        return @__zest_div_floor(vec.coerceTo(T, a), vec.coerceTo(T, b));
    }
    return @__zest_div_floor(@as(T, a), @as(T, b));
}

/// Truncating division. Rounds toward zero. Integer form matches `/` and pairs with `rem`.
pub inline fn divTrunc(a: anytype, b: anytype) vec.PeerType(@TypeOf(a), @TypeOf(b)) {
    const T = vec.PeerType(@TypeOf(a), @TypeOf(b));
    if (!numericPeerOk(T)) {
        @compileError("divTrunc expects an integer or floating-point scalar or vector");
    }
    if (T == comptime_int or T == comptime_float) {
        return @__zest_div_trunc(@as(T, a), @as(T, b));
    }
    if (meta.isVector(T)) {
        return @__zest_div_trunc(vec.coerceTo(T, a), vec.coerceTo(T, b));
    }
    return @__zest_div_trunc(@as(T, a), @as(T, b));
}

/// Ceiling division. Rounds toward positive infinity.
pub inline fn divCeil(a: anytype, b: anytype) vec.PeerType(@TypeOf(a), @TypeOf(b)) {
    const T = vec.PeerType(@TypeOf(a), @TypeOf(b));
    if (!numericPeerOk(T)) {
        @compileError("divCeil expects an integer or floating-point scalar or vector");
    }
    if (T == comptime_int or T == comptime_float) {
        return @__zest_div_ceil(@as(T, a), @as(T, b));
    }
    if (meta.isVector(T)) {
        return @__zest_div_ceil(vec.coerceTo(T, a), vec.coerceTo(T, b));
    }
    return @__zest_div_ceil(@as(T, a), @as(T, b));
}

/// Exact division. Caller guarantees a zero remainder.
pub inline fn divExact(a: anytype, b: anytype) vec.PeerType(@TypeOf(a), @TypeOf(b)) {
    const T = vec.PeerType(@TypeOf(a), @TypeOf(b));
    if (!numericPeerOk(T)) {
        @compileError("divExact expects an integer or floating-point scalar or vector");
    }
    if (T == comptime_int or T == comptime_float) {
        return @__zest_div_exact(@as(T, a), @as(T, b));
    }
    if (meta.isVector(T)) {
        return @__zest_div_exact(vec.coerceTo(T, a), vec.coerceTo(T, b));
    }
    return @__zest_div_exact(@as(T, a), @as(T, b));
}

// Precondition: a >= 0 and b > 0.
pub inline fn ceilDiv(a: anytype, b: anytype) @TypeOf(a, b) {
    const T = @TypeOf(a, b);
    if (T == comptime_int) {
        builtin.assume(a >= 0);
        builtin.assume(b > 0);
        return if (a != 0) (a - 1) / b + 1 else 0;
    }
    if (!meta.isInt(T)) {
        @compileError("ceilDiv expects an integer type");
    }
    const lhs = @as(T, a);
    const rhs = @as(T, b);
    const zero = @as(T, 0);
    const one = @as(T, 1);
    if (meta.isSignedInt(T)) builtin.assume(lhs >= zero);
    builtin.assume(rhs > zero);
    return if (lhs != zero) (lhs - one) / rhs + one else zero;
}

// Precondition: n >= 0 and alignment > 0.
pub inline fn alignDown(n: anytype, alignment: anytype) @TypeOf(n, alignment) {
    const T = @TypeOf(n, alignment);
    if (T == comptime_int) {
        builtin.assume(n >= 0);
        builtin.assume(alignment > 0);
        return (n / alignment) * alignment;
    }
    if (!meta.isInt(T)) {
        @compileError("alignDown expects an integer type");
    }
    const lhs = @as(T, n);
    const rhs = @as(T, alignment);
    const zero = @as(T, 0);
    if (meta.isSignedInt(T)) builtin.assume(lhs >= zero);
    builtin.assume(rhs > zero);
    return (lhs / rhs) * rhs;
}

// Precondition: n >= 0 and alignment > 0.
pub inline fn alignUp(n: anytype, alignment: anytype) @TypeOf(n, alignment) {
    const T = @TypeOf(n, alignment);
    if (T == comptime_int) {
        builtin.assume(n >= 0);
        builtin.assume(alignment > 0);
        return ceilDiv(n, alignment) * alignment;
    }
    if (!meta.isInt(T)) {
        @compileError("alignUp expects an integer type");
    }
    const lhs = @as(T, n);
    const rhs = @as(T, alignment);
    const zero = @as(T, 0);
    if (meta.isSignedInt(T)) builtin.assume(lhs >= zero);
    builtin.assume(rhs > zero);
    return ceilDiv(lhs, rhs) * rhs;
}
