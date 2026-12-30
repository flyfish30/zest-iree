// Standard library root. Submodules are re-exported with `pub const`.
pub const builtin = @import("builtin");
pub const meta = @import("meta.zig");
pub const math = @import("math.zig");
pub const vec = @import("vec.zig");
pub const mem = @import("mem.zig");
pub const layout = @import("layout.zig");
pub const tile = @import("tile.zig");
pub const arch = @import("arch/arch.zig");
pub const abi = @import("abi.zig");
pub const stencil = @import("stencil.zig");
pub const flow = @import("flow.zig");
