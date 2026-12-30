// Compile-time type queries. Built only from `@typeInfo` and `@sizeOf`.

pub fn isInt(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .int => true,
        else => false,
    };
}

pub fn isSignedInt(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .int => |info| info.signedness == .signed,
        else => false,
    };
}

pub fn isUnsignedInt(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .int => |info| info.signedness == .unsigned,
        else => false,
    };
}

pub fn isFloat(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .float => true,
        else => false,
    };
}

pub fn isNumericScalar(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .int, .float, .comptime_int, .comptime_float => true,
        else => false,
    };
}

pub fn isNumericType(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .int, .float, .comptime_int, .comptime_float => true,
        .vector => |info| isNumericScalar(info.child),
        else => false,
    };
}

pub fn isVector(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .vector => true,
        else => false,
    };
}

pub fn isPointer(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => true,
        else => false,
    };
}

pub fn elemType(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .vector => |info| info.child,
        .pointer => |info| info.child,
        else => @compileError("elemType expects a vector or a pointer"),
    };
}

pub fn wideningWay(comptime ElemA: type, comptime ElemAcc: type) comptime_int {
    if (!(isInt(ElemA) or isFloat(ElemA)) or !(isInt(ElemAcc) or isFloat(ElemAcc))) {
        @compileError("wideningWay expects scalar numeric types");
    }
    if (@sizeOf(ElemAcc) < @sizeOf(ElemA)) {
        @compileError("wideningWay requires ElemAcc to be at least as wide as ElemA");
    }
    if (@sizeOf(ElemAcc) % @sizeOf(ElemA) != 0) {
        @compileError("wideningWay requires @sizeOf(ElemAcc) to be a multiple of @sizeOf(ElemA)");
    }
    return switch (@sizeOf(ElemAcc) / @sizeOf(ElemA)) {
        1, 2, 4 => |w| w,
        else => @compileError("widening way must be 1, 2, or 4"),
    };
}

pub fn defaultGemmAccType(comptime ElemA: type, comptime ElemB: type) type {
    return switch (.{ ElemA, ElemB }) {
        .{ f32, f32 }, .{ f16, f16 }, .{ bf16, bf16 } => f32,
        .{ f64, f64 } => f64,
        .{ i8, i8 }, .{ i8, u8 }, .{ u8, i8 }, .{ i16, i16 }, .{ i32, i32 } => i32,
        .{ u8, u8 }, .{ u16, u16 }, .{ u32, u32 } => u32,
        else => @compileError("unsupported GEMM operand pair"),
    };
}
