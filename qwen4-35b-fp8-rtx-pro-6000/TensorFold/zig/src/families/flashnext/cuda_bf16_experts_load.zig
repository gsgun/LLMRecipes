//! A draft head's fused BF16 routed experts (`experts.gate_up_proj`, `experts.down_proj`) as block-FP8 experts:
//! each 128x128 block's E4M3 codes at the scale that puts its largest weight on 448, for Fp8Experts (W8A16).
//! Only the MTP head's layer loads this way: its drafts are verified, so the rounding costs acceptance, never a token.
const std = @import("std");
const cuda = @import("cuda");
const experts = @import("cuda_modelopt_experts.zig");
const fp8 = @import("cuda_fp8_experts_load.zig");
const wt = @import("cuda_prompt_wt.zig");
const fx = cuda.experts.Fp8Experts;

const blk = fx.block;

/// Whether `prefix`'s routed experts are the fused BF16 pair.
pub fn present(store: *const wt.Store, prefix: []const u8) bool {
    var buf: [512]u8 = undefined;
    return store.has(std.fmt.bufPrint(&buf, "{s}.experts.gate_up_proj", .{prefix}) catch return false);
}

fn promote(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// The E4M3 code nearest `a` (0 <= a <= 448, ties to the even code), its sign bit clear.
pub fn code(a: f32) u8 {
    if (!(a > 0)) return 0;
    if (a >= 448) return 0x7e;
    const sub = a * 512; // the subnormals' step is 2^-9
    if (sub < 8) return @intFromFloat(@round(sub)); // 8 rounds onto the first normal code, 0x08
    const parts = std.math.frexp(a); // a = significand * 2^exponent, significand in [0.5, 1)
    var e: i32 = parts.exponent - 1;
    var m: i32 = @intFromFloat(@round((parts.significand * 2 - 1) * 8));
    if (m == 8) {
        m = 0;
        e += 1;
    }
    return @intCast(@min(((e + 7) << 3) | m, 0x7e));
}

/// `rows` x `cols` BF16 weights from `src` as E4M3 codes into `out`, each 128x128 block's scale into `scale`.
fn quantize(src: []const u8, rows: usize, cols: usize, out: []u8, scale: []f32) !void {
    const cb = cols / blk;
    for (0..rows / blk) |rb| for (0..cb) |kb| {
        var top: f32 = 0;
        for (0..blk) |r| for (0..blk) |c| {
            const at = ((rb * blk + r) * cols + kb * blk + c) * 2;
            const v = @abs(promote(std.mem.readInt(u16, src[at..][0..2], .little)));
            if (!std.math.isFinite(v)) return error.UnsupportedQuantization;
            top = @max(top, v);
        };
        const s: f32 = if (top > 0) top / 448.0 else 1.0;
        scale[rb * cb + kb] = s;
        for (0..blk) |r| for (0..blk) |c| {
            const i = (rb * blk + r) * cols + kb * blk + c;
            const bits = std.mem.readInt(u16, src[2 * i ..][0..2], .little);
            out[i] = code(@abs(promote(bits)) / s) | @as(u8, if (bits & 0x8000 != 0) 0x80 else 0);
        };
    };
}

/// The layer's `count` experts on one GPU, in cuda_fp8_experts_load.zig's buffers.
pub fn load(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, dims: usize, width: usize, count: usize) !experts.Owned {
    if (world != 1) return error.UnevenExpertSplit;
    const one = try fp8.Shape.of(dims, width);
    var buf: [512]u8 = undefined;
    const gate_up = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.experts.gate_up_proj", .{prefix}));
    if (!gate_up.is(.bf16, &.{ count, 2 * width, dims }) or gate_up.bytes.len != count * 2 * width * dims * 2) return error.UnexpectedTensor;
    var up = try cuda.DeviceBuffer.alloc(d, count * one.up * 4);
    errdefer up.free();
    var down = try cuda.DeviceBuffer.alloc(d, count * one.down * 4);
    errdefer down.free();
    const up_scale = try a.alloc(f32, count * one.up_scale);
    defer a.free(up_scale);
    const down_scale = try a.alloc(f32, count * one.down_scale);
    defer a.free(down_scale);
    const codes = try a.alloc(u8, 2 * width * dims);
    defer a.free(codes);
    const up_words = try a.alloc(u32, one.up);
    defer a.free(up_words);
    const down_words = try a.alloc(u32, one.down);
    defer a.free(down_words);
    const half = width * dims;
    for (0..count) |i| {
        // the fused rows: gate first, then up (chunk(2) over the output rows)
        const src = gate_up.bytes[i * 4 * half ..][0 .. 4 * half];
        const us = up_scale[i * one.up_scale ..][0..one.up_scale];
        try quantize(src[0 .. 2 * half], width, dims, codes[0..half], us[0 .. one.up_scale / 2]);
        try quantize(src[2 * half ..], width, dims, codes[half..], us[one.up_scale / 2 ..]);
        try fx.packGateUp(a, up_words, codes[0..half], codes[half..], width, dims);
        try up.upload(i * one.up * 4, std.mem.sliceAsBytes(up_words));
    }
    const down_t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.experts.down_proj", .{prefix}));
    if (!down_t.is(.bf16, &.{ count, dims, width }) or down_t.bytes.len != count * half * 2) return error.UnexpectedTensor;
    for (0..count) |i| {
        try quantize(down_t.bytes[i * 2 * half ..][0 .. 2 * half], dims, width, codes[0..half], down_scale[i * one.down_scale ..][0..one.down_scale]);
        fx.packOne(down_words, codes[0..half], dims, width);
        try down.upload(i * one.down * 4, std.mem.sliceAsBytes(down_words));
    }
    var us = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_scale));
    errdefer us.free();
    const ds = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_scale));
    return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = width, .dims = dims, .count = count, .format = .fp8g };
}

test {
    _ = code;
}

test "every E4M3 code is its own nearest code, and a value between two codes takes the nearer" {
    const e4m3 = @import("core").quant.fp8.e4m3;
    for (0..0x7f) |b| try std.testing.expectEqual(@as(u8, @intCast(b)), code(@floatCast(e4m3(@intCast(b)))));
    for (0..0x7e) |b| {
        const lo: f32 = @floatCast(e4m3(@intCast(b)));
        const hi: f32 = @floatCast(e4m3(@intCast(b + 1)));
        try std.testing.expectEqual(@as(u8, @intCast(b)), code(lo + (hi - lo) * 0.25));
        try std.testing.expectEqual(@as(u8, @intCast(b + 1)), code(lo + (hi - lo) * 0.75));
    }
    try std.testing.expectEqual(@as(u8, 0x7e), code(1000));
}
