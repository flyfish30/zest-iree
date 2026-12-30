// Compile-time fusion DAG constructors. Handles never escape to runtime.
pub const Node = @__zest_type(.flow_node);

pub inline fn input(view: anytype, comptime opts: anytype) Node {
    return @__zest_flow_input(view, opts);
}

pub inline fn fromTile(acc: anytype) Node {
    return @__zest_flow_from_tile(acc);
}

pub inline fn elemwise(inputs: anytype, comptime body_fn: anytype, extra_args: anytype) Node {
    return @__zest_flow_elemwise(inputs, body_fn, extra_args);
}

pub inline fn sepLinear(src: Node, comptime spec: anytype) Node {
    return @__zest_flow_sep_linear(src, spec);
}

pub inline fn sep1d(src: Node, comptime spec: anytype) Node {
    return @__zest_flow_sep_1d(src, spec);
}

pub inline fn window2d(inputs: anytype, comptime opts: anytype, comptime body_fn: anytype, extra_args: anytype) Node {
    return @__zest_flow_window_2d(inputs, opts, body_fn, extra_args);
}

pub inline fn downsample(src: Node, comptime spec: anytype) Node {
    return @__zest_flow_downsample(src, spec);
}

pub inline fn upsample(src: Node, comptime spec: anytype) Node {
    return @__zest_flow_upsample(src, spec);
}

pub inline fn reduce(src: Node, comptime spec: anytype) Node {
    return @__zest_flow_reduce(src, spec);
}

pub inline fn emit(sinks: anytype, opts: anytype) void {
    @__zest_flow_emit(sinks, opts);
}

pub inline fn scratchBytes(comptime spec: anytype, width: i64) i64 {
    return @__zest_flow_scratch_bytes(spec, width);
}
