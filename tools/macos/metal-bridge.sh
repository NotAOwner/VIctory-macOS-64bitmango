#!/bin/sh
# Builds the bridge to Metal for GPU=metal (crates/gdkrt-gpu/src/metal):
#   tools/macos/metal-bridge.sh OUTPUT_DIR WINDOWS_CC
# It writes OUTPUT_DIR/x86_64-unix/gdkrt_metal.so, an x86_64 macOS library
# that calls Metal, and OUTPUT_DIR/x86_64-windows/gdkrt_metal.dll, a PE stub
# marked as a Wine builtin DLL. Wine loads the stub with the library as its
# unix side when OUTPUT_DIR is on WINEDLLPATH. gdkrt loads the stub by its
# full path (METAL_DLL) or from beside gdkrt.exe; Wine then loads
# the WINEDLLPATH copy and binds the library to it.
#
# WINDOWS_CC is the llvm-mingw clang for x86_64-w64-mingw32. The sources are
# kept here because the repository's asset policy allows shell scripts but
# not C or Objective-C files. The library is x86_64 because gdkrt.exe runs
# under Rosetta: one process, one architecture. macOS 15 is the floor: the
# backend keeps all its memory resident through one MTLResidencySet.
set -e
out="$1"
cc="$2"
[ -n "$out" ] && [ -n "$cc" ] || { echo "usage: $0 OUTPUT_DIR WINDOWS_CC" >&2; exit 2; }
mkdir -p "$out/x86_64-unix" "$out/x86_64-windows"
so="$out/x86_64-unix/gdkrt_metal.so"
dll="$out/x86_64-windows/gdkrt_metal.dll"
so_tmp="$so.tmp.$$"
# The stub is linked under its real file name, in a folder of its own: GNU ld
# writes the output's name into the DLL as its module name, and Wine looks
# for the builtin and its unix library by that name (a stub linked as
# gdkrt_metal.dll.tmp.<pid> loads without its unix library).
dll_dir_tmp="$out/x86_64-windows/.tmp.$$"
mkdir -p "$dll_dir_tmp"
dll_tmp="$dll_dir_tmp/gdkrt_metal.dll"
trap 'rm -f "$so_tmp" "$dll_tmp"' EXIT

/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -fvisibility=hidden \
    -Wall -Wno-unused-function -dynamiclib -install_name @rpath/gdkrt_metal.so -o "$so_tmp" \
    -x objective-c - -framework Metal -framework QuartzCore -framework Foundation -framework CoreGraphics -weak_framework MetalFX <<'OBJC'
// The unix side of gdkrt's Metal backend. Wine calls these entries from
// gdkrt.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack (1 MiB). Every argument struct holds only
// 64-bit words and byte arrays, so Win64 and SysV lay it out alike; the Rust
// side (crates/gdkrt-gpu/src/metal/bridge.rs) declares the same structs.
//
// Objects are handed to the PE side as handles: a retained pointer as a
// 64-bit word, released by the release entry. Both halves share one address
// space, so the PE side's memory (command streams, argument bytes, uploads)
// is read here in place.
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#import <CoreGraphics/CoreGraphics.h>
#import <MetalFX/MetalFX.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <math.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#define ABI 16

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLSharedEvent> event;
// Every resource is untracked, so Metal orders nothing by itself: every
// encoder waits for this fence when it starts and updates it when it ends,
// which keeps all work on the queue in order (to be relaxed later).
static id<MTLFence> fence;
static id<MTLResidencySet> residency;
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
static int residency_added;
static u64 residency_removed;
// From macbox f1bae746: what the residency set holds, by kind, for the stats line: wraps
// of title memory, texture heaps (streamed and render-target), buffer heaps, textures and
// buffers of their own. Counted as each is made resident and as it leaves.
static NSString *const WRAP_LABEL = @"wrap";
static _Atomic u64 res_wrap_cnt, res_wrap_bytes;
static _Atomic u64 res_th_cnt, res_th_bytes;
static _Atomic u64 res_rh_cnt, res_rh_bytes;
static _Atomic u64 res_bh_cnt, res_bh_bytes;
static _Atomic u64 res_stex_cnt, res_stex_bytes;
static _Atomic u64 res_sbuf_cnt, res_sbuf_bytes;
// Metal IR (converted MTLLibrary + reflection) and sharded MTLBinaryArchive cache.
// `read_archives` is loaded once at init and never mutated, so all pipeline worker
// threads look up cached binaries lock-free in parallel. Cache misses compile and
// return immediately, then record asynchronously into a small <=32 MiB delta shard
// on a background serial queue (never blocking lookups or stalling on huge saves).
static NSString *ir_cache_dir;
static NSString *archive_root;
static NSString *write_archive_path;
static NSMutableDictionary<NSString *, NSArray *> *ir_cache;
static os_unfair_lock ir_cache_lock = OS_UNFAIR_LOCK_INIT;
static NSArray<id<MTLBinaryArchive>> *read_archives;
static id<MTLBinaryArchive> write_archive;
static int write_archive_loaded;
static int write_shard_idx;
static dispatch_queue_t archive_save_queue;
static _Atomic u64 archive_dirty_count, archive_save_scheduled, archive_pending;
static _Atomic u64 archive_hits, archive_misses;
static int gpu_family;
static id<MTLBuffer> ambient_cells, ambient_points;

static const u64 ARCHIVE_SHARD_MAX_BYTES = 32ull << 20;
static const int ARCHIVE_MAX_SHARDS = 31;

static NSString *archive_shard_path(int idx)
{
    if (!archive_root) return nil;
    if (idx <= 0) return [archive_root stringByAppendingPathComponent:@"pipelines.metallib"];
    return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-%02d.metallib", idx]];
}

static u64 file_size_bytes(NSString *path)
{
    if (!path) return 0;
    struct stat st;
    return (stat(path.UTF8String, &st) == 0 && st.st_size > 0) ? (u64)st.st_size : 0;
}

static void init_cache(void)
{
    for (gpu_family = 1010; gpu_family > 1001 && ![device supportsFamily:(MTLGPUFamily)gpu_family]; gpu_family--) {}
    ir_cache = [NSMutableDictionary new];
    if (getenv("METAL_NO_CACHE")) return;
    const char *raw = getenv("METAL_CACHE");
    if (!raw || !raw[0]) raw = getenv("CACHE_DIR");
    if (!raw || !raw[0]) return;
    // Convert Wine Z:\... paths to POSIX /...
    char buf[1024];
    size_t i = 0, o = 0;
    if ((raw[0] == 'Z' || raw[0] == 'z') && raw[1] == ':') i = 2;
    for (; raw[i] && o + 1 < sizeof(buf); i++) buf[o++] = raw[i] == '\\' ? '/' : raw[i];
    buf[o] = 0;
    if (buf[0] != '/') return;
    NSString *base = [NSString stringWithUTF8String:buf];
    // v2 on Apple 9: its converter flags changed, so older entries must not be reused.
    NSString *tag = [NSString stringWithFormat:@"metal-cache-v%d-f%d", gpu_family == 1009 ? 2 : 1, gpu_family];
    NSString *root = [base stringByAppendingPathComponent:tag];
    ir_cache_dir = [root stringByAppendingPathComponent:@"ir"];
    archive_root = root;
    NSError *err = nil;
    if (![[NSFileManager defaultManager] createDirectoryAtPath:ir_cache_dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        ir_cache_dir = nil;
        archive_root = nil;
        return;
    }
    dispatch_queue_attr_t qa = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_BACKGROUND, 0);
    archive_save_queue = dispatch_queue_create("gdkrt.metal.archive_save", qa);
    NSMutableArray<id<MTLBinaryArchive>> *loaded = [NSMutableArray new];
    int last_existing = -1;
    u64 last_size = 0;
    for (int idx = 0; idx <= ARCHIVE_MAX_SHARDS; idx++) {
        NSString *p = archive_shard_path(idx);
        u64 sz = file_size_bytes(p);
        if (!sz) continue;
        MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
        bd.url = [NSURL fileURLWithPath:p];
        err = nil;
        id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:bd error:&err];
        if (a) {
            [loaded addObject:a];
            last_existing = idx;
            last_size = sz;
        } else {
            fprintf(stderr, "gdkrt_metal: binary archive %s reload failed (%s), skipping\n",
                    p.lastPathComponent.UTF8String ?: "?", err.localizedDescription.UTF8String ?: "?");
        }
    }
    read_archives = [loaded copy];
    if (last_existing < 0) {
        write_shard_idx = 0;
    } else if (last_size < ARCHIVE_SHARD_MAX_BYTES) {
        write_shard_idx = last_existing;
    } else if (last_existing < ARCHIVE_MAX_SHARDS) {
        write_shard_idx = last_existing + 1;
    } else {
        write_shard_idx = ARCHIVE_MAX_SHARDS;
    }
    write_archive_path = archive_shard_path(write_shard_idx);
}

static void ensure_write_archive_on_queue(void)
{
    if (write_archive_loaded) return;
    write_archive_loaded = 1;
    if (!write_archive_path) return;
    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    NSError *err = nil;
    u64 sz = file_size_bytes(write_archive_path);
    if (sz > 0 && sz < ARCHIVE_SHARD_MAX_BYTES) {
        bd.url = [NSURL fileURLWithPath:write_archive_path];
        write_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
    }
    if (!write_archive) {
        bd.url = nil;
        write_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
    }
}

static void save_archive_on_queue(void)
{
    if (!write_archive || !write_archive_path) return;
    u64 dirty = atomic_exchange(&archive_dirty_count, 0);
    if (!dirty) return;
    NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", write_archive_path, (int)getpid()];
    NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
    NSError *err = nil;
    BOOL ok = [write_archive serializeToURL:tmp_url error:&err];
    if (ok) {
        rename(tmp.UTF8String, write_archive_path.UTF8String);
        if (file_size_bytes(write_archive_path) >= ARCHIVE_SHARD_MAX_BYTES && write_shard_idx < ARCHIVE_MAX_SHARDS) {
            write_shard_idx++;
            write_archive_path = archive_shard_path(write_shard_idx);
            MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
            write_archive = [device newBinaryArchiveWithDescriptor:bd error:nil];
        }
    } else {
        unlink(tmp.UTF8String);
    }
}

static void mark_archive_dirty_on_queue(void)
{
    u64 n = atomic_fetch_add(&archive_dirty_count, 1) + 1;
    if (!archive_save_queue) return;
    if (n >= 64) {
        save_archive_on_queue();
        return;
    }
    if (atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15LL * NSEC_PER_SEC), archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
            atomic_store(&archive_save_scheduled, 0);
        });
    }
}

static int archive_write_enabled(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && archive_save_queue != nil;
}

static void enqueue_archive_add(void (^add_fn)(id<MTLBinaryArchive>))
{
    if (!archive_write_enabled()) return;
    if (atomic_fetch_add(&archive_pending, 1) >= 128) {
        atomic_fetch_sub(&archive_pending, 1);
        return;
    }
    dispatch_async(archive_save_queue, ^{
        @autoreleasepool {
            ensure_write_archive_on_queue();
            if (write_archive) {
                add_fn(write_archive);
                mark_archive_dirty_on_queue();
            }
        }
        atomic_fetch_sub(&archive_pending, 1);
    });
}
// Serials are taken and committed under this lock, so they rise in the
// queue's order.
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
static u64 last_serial;
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
static _Atomic u64 *error_word;
// Nanoseconds the GPU spent running command buffers, summed.
static _Atomic u64 *gpu_word;

static u64 now_ns(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return mach_absolute_time() * base.numer / base.denom;
}

// Opt-in GPU stream profiler (`METAL_STATS=1`): summarizes per-frame
// Metal encoder/draw/dispatch/barrier/residency counts every ~5 s on stderr.
static int metal_stats = -1;
struct stream_stats {
    u64 frames, cbs, words, tlab_bytes;
    u64 compute_enc, render_enc, blit_enc;
    u64 dispatches, draws, mesh_draws;
    u64 ind_c_batches, ind_c_calls, ind_r_batches, ind_r_calls;
    u64 barriers_c, barriers_r, ambient, sync_depth, clear_uav, res_commits;
    u64 res_commit_ns;
    // Render passes that take up the targets of the pass before them (loaded, not cleared),
    // render passes that end with nothing drawn (each a clear of its own in the opening on
    // 1 December, about 9 us of GPU time), and compute passes of one or two dispatches.
    u64 resumed, empty_passes, small_compute;
    u64 last_report_ns;
};
static struct stream_stats gstats;

// With `METAL_STATS`: GPU time by pass, from Metal's timestamp counters at pass
// boundaries, taken for one command buffer in 16. Kinds: 0 compute, 1 render, 2 blit; compute
// passes of one or two dispatches and render passes without a draw are also counted apart.
#define PT_SAMPLES 4096
struct pass_times {
    u64 cbs, n[5];
    double span, cb_gpu, ns[5], gaps;
};
static struct pass_times ptimes;
// Render passes by kind (width, height, colour targets, depth, whether a target is cleared):
// passes, draws, ns in all, in the vertex-side stages and in the fragment stage, since the
// last report. Under ptimes_lock.
#define RP_KINDS 48
struct rp_kind { u64 key, n, draws; double ns, vns, fns; };
static struct rp_kind rp_kinds[RP_KINDS];
static void rp_kind_add(u64 key, u64 draws, double ns, double vns, double fns)
{
    struct rp_kind *k = NULL;
    for (int i = 0; i < RP_KINDS; i++) {
        if (rp_kinds[i].n && rp_kinds[i].key == key) { k = &rp_kinds[i]; break; }
        if (!rp_kinds[i].n && !k) k = &rp_kinds[i];
    }
    if (!k) return;
    k->key = key; k->n++; k->draws += draws; k->ns += ns; k->vns += vns; k->fns += fns;
}
static int rp_kind_cmp(const void *a, const void *b)
{
    double x = ((const struct rp_kind *)a)->ns, y = ((const struct rp_kind *)b)->ns;
    return x < y ? 1 : x > y ? -1 : 0;
}
static void rp_kinds_report(u64 cbs)
{
    struct rp_kind t[RP_KINDS];
    memcpy(t, rp_kinds, sizeof(t));
    memset(rp_kinds, 0, sizeof(rp_kinds));
    qsort(t, RP_KINDS, sizeof(t[0]), rp_kind_cmp);
    char line[1800];
    int n = snprintf(line, sizeof(line), "gdkrt_metal: render passes by kind over %llu command buffers (size, colour targets, d depth, c cleared: passes a buffer, ms a buffer, us each of which vertex side and fragment, draws each):", cbs);
    for (int i = 0; i < 14 && t[i].n && n < 1700; i++)
        n += snprintf(line + n, sizeof(line) - n, " %llux%llu %lluc%s%s: %.2f %.3f %.0f (%.0f %.0f) %.1f;",
                      t[i].key & 0x3fff, t[i].key >> 14 & 0x3fff, t[i].key >> 28 & 15, t[i].key >> 32 & 1 ? "d" : "", t[i].key >> 33 & 1 ? "c" : "",
                      (double)t[i].n / cbs, t[i].ns / cbs / 1e6, t[i].ns / t[i].n / 1e3, t[i].vns / t[i].n / 1e3, t[i].fns / t[i].n / 1e3,
                      (double)t[i].draws / t[i].n);
    fprintf(stderr, "%s\n", line);
}
static os_unfair_lock ptimes_lock = OS_UNFAIR_LOCK_INIT;
static _Atomic u64 ptimes_calls;
static id<MTLCounterSet> timestamp_set(void)
{
    static id<MTLCounterSet> set;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        for (id<MTLCounterSet> cs in device.counterSets)
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]
                && [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) set = cs;
    });
    return set;
}
// `METAL_STATS=2`: in the command buffers whose passes are timed, every dispatch gets
// a compute pass of its own, and the passes' times are summed by pipeline (its handle, which
// `PROGRAM_STATS` names). A pass of one dispatch also carries the pass's own cost,
// about 18 us for the smallest; the dispatches of a timed buffer do not overlap.
#define PT_PIPES 16384
struct pipe_time { u64 handle, n; double ns; };
static struct pipe_time pipe_times[PT_PIPES];
static void pipe_time_add(u64 handle, double ns)
{
    for (u64 i = (handle >> 4) * 0x9E3779B97F4A7C15ull >> 50, tries = 0; tries < PT_PIPES; i = (i + 1) % PT_PIPES, tries++) {
        struct pipe_time *e = &pipe_times[i % PT_PIPES];
        if (e->handle == handle || !e->handle) { e->handle = handle; e->n++; e->ns += ns; return; }
    }
}
static int by_ns(const void *a, const void *b)
{
    double x = ((const struct pipe_time *)a)->ns, y = ((const struct pipe_time *)b)->ns;
    return x < y ? 1 : x > y ? -1 : 0;
}
static void pipe_times_report(u64 cbs_total)
{
    static struct pipe_time sorted[PT_PIPES];
    os_unfair_lock_lock(&ptimes_lock);
    memcpy(sorted, pipe_times, sizeof(sorted));
    os_unfair_lock_unlock(&ptimes_lock);
    qsort(sorted, PT_PIPES, sizeof(sorted[0]), by_ns);
    if (!sorted[0].handle || !cbs_total) return;
    double all = 0; u64 calls = 0, pipes = 0;
    for (int i = 0; i < PT_PIPES && sorted[i].handle; i++) { all += sorted[i].ns; calls += sorted[i].n; pipes++; }
    fprintf(stderr, "gdkrt_metal: dispatch times so far over %llu command buffers: %.2f ms a buffer in %.1f dispatches over %llu pipelines; the costliest (handle calls ms-a-buffer us-each):",
            cbs_total, all / cbs_total / 1e6, (double)calls / cbs_total, pipes);
    for (int i = 0; i < 40 && sorted[i].handle; i++)
        fprintf(stderr, " %llx %.2f %.3f %.0f;", sorted[i].handle, (double)sorted[i].n / cbs_total, sorted[i].ns / cbs_total / 1e6, sorted[i].ns / sorted[i].n / 1e3);
    fprintf(stderr, "\n");
}
static _Atomic u64 ptimes_cbs_total;
static int stats_level(void);

static void ptimes_report(void)
{
    os_unfair_lock_lock(&ptimes_lock);
    struct pass_times t = ptimes;
    memset(&ptimes, 0, sizeof(ptimes));
    os_unfair_lock_unlock(&ptimes_lock);
    if (!t.cbs) return;
    static const char *names[5] = {"compute", "render", "blit", "compute of 1-2 dispatches", "render without a draw"};
    char line[600];
    int n = snprintf(line, sizeof(line), "gdkrt_metal: pass times over %llu command buffers: first pass to last %.2f ms each (Metal's own %.2f ms), between passes %.2f ms;",
                     t.cbs, t.span / t.cbs / 1e6, t.cb_gpu / t.cbs / 1e6, t.gaps / t.cbs / 1e6);
    for (int k = 0; k < 5 && n < 560; k++)
        n += snprintf(line + n, sizeof(line) - n, " %s %.1f passes %.2f ms (%.0f us each)%s", names[k], (double)t.n[k] / t.cbs,
                      t.ns[k] / t.cbs / 1e6, t.n[k] ? t.ns[k] / t.n[k] / 1e3 : 0.0, k < 4 ? "," : "");
    fprintf(stderr, "%s\n", line);
    os_unfair_lock_lock(&ptimes_lock);
    rp_kinds_report(t.cbs);
    os_unfair_lock_unlock(&ptimes_lock);
    if (stats_level() >= 2) pipe_times_report(atomic_load(&ptimes_cbs_total));
}

static int stats_level(void)
{
    static int level = -1;
    if (level < 0) {
        const char *v = getenv("METAL_STATS");
        level = v ? atoi(v) : 0;
    }
    return level;
}

static int stats_enabled(void)
{
    if (metal_stats < 0) {
        const char *v = getenv("METAL_STATS");
        metal_stats = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return metal_stats;
}

static void stats_maybe_report_locked(void)
{
    if (!stats_enabled()) return;
    gstats.frames++;
    u64 now = now_ns();
    if (!gstats.last_report_ns) {
        gstats.last_report_ns = now;
        return;
    }
    u64 dt_ns = now - gstats.last_report_ns;
    if (dt_ns < 5000000000ull || !gstats.frames) return;
    double f = (double)gstats.frames;
    os_unfair_lock_lock(&residency_lock);
    u64 res_allocs = residency ? residency.allocationCount : 0;
    u64 res_bytes = residency ? residency.allocatedSize : 0;
    os_unfair_lock_unlock(&residency_lock);
    fprintf(stderr,
            "gdkrt_metal: stats/frame (n=%llu %.1fs): cbs=%.1f enc(c=%.1f r=%.1f b=%.1f) "
            "disp=%.1f draw=%.1f mesh=%.1f ind(c=%.1f/%.1f r=%.1f/%.1f) "
            "bar(c=%.1f r=%.1f) amb=%.1f sdepth=%.1f clruav=%.1f res_commit=%.2f(%.2fms) "
            "passes(resumed=%.1f empty=%.1f small_compute=%.1f) "
            "tlab=%.0fKiB res=%llu(%.2fGiB w=%llu/%.2fG th=%llu/%.2fG rh=%llu/%.2fG bh=%llu/%.2fG st=%llu/%.2fG sb=%llu/%.2fG) "
            "dev=%.2fGiB arch=%llu/%llu\n",
            gstats.frames, dt_ns * 1e-9,
            gstats.cbs / f, gstats.compute_enc / f, gstats.render_enc / f, gstats.blit_enc / f,
            gstats.dispatches / f, gstats.draws / f, gstats.mesh_draws / f,
            gstats.ind_c_batches / f, gstats.ind_c_calls / f,
            gstats.ind_r_batches / f, gstats.ind_r_calls / f,
            gstats.barriers_c / f, gstats.barriers_r / f,
            gstats.ambient / f, gstats.sync_depth / f, gstats.clear_uav / f,
            gstats.res_commits / f, (gstats.res_commit_ns * 1e-6) / f,
            gstats.resumed / f, gstats.empty_passes / f, gstats.small_compute / f,
            (gstats.tlab_bytes / f) / 1024.0,
            res_allocs, res_bytes / 1073741824.0,
            atomic_load(&res_wrap_cnt), atomic_load(&res_wrap_bytes) / 1073741824.0,
            atomic_load(&res_th_cnt), atomic_load(&res_th_bytes) / 1073741824.0,
            atomic_load(&res_rh_cnt), atomic_load(&res_rh_bytes) / 1073741824.0,
            atomic_load(&res_bh_cnt), atomic_load(&res_bh_bytes) / 1073741824.0,
            atomic_load(&res_stex_cnt), atomic_load(&res_stex_bytes) / 1073741824.0,
            atomic_load(&res_sbuf_cnt), atomic_load(&res_sbuf_bytes) / 1073741824.0,
            device ? device.currentAllocatedSize / 1073741824.0 : 0.0,
            atomic_load(&archive_hits), atomic_load(&archive_misses));
    ptimes_report();
    memset(&gstats, 0, sizeof(gstats));
    gstats.last_report_ns = now;
}

#define SAY(field, ...) snprintf(field, sizeof(field), __VA_ARGS__)
#define OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))

static u64 hand_out(id object) { return (u64)(uintptr_t)(__bridge_retained void *)object; }

// GPU memory and residency summary, reported on GPU errors and refused wraps.
static void say_memory(const char *when)
{
    os_unfair_lock_lock(&residency_lock);
    u64 resident = residency.allocatedSize, count = residency.allocationCount;
    os_unfair_lock_unlock(&residency_lock);
    fprintf(stderr, "gdkrt_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set; residency set %.1f GiB in %llu allocations\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            resident / 1073741824.0, count);
}

static void make_resident(id<MTLAllocation> allocation)
{
    os_unfair_lock_lock(&residency_lock);
    [residency addAllocation:allocation];
    residency_added = 1;
    os_unfair_lock_unlock(&residency_lock);
}

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
struct init_args { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers; char name[64]; char err[128]; };
static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        if (!device) {
            device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            event = [device newSharedEvent];
            fence = [device newFence];
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            rd.label = @"gdkrt";
            rd.initialCapacity = 4096;
            NSError *e = nil;
            residency = [device newResidencySetWithDescriptor:rd error:&e];
            if (residency) {
                [residency requestResidency];
                [queue addResidencySet:residency];
            }
            init_cache();
        }
        if (!device || !queue || !event || !fence || !residency) {
            SAY(a->err, "no Metal device, queue, event or residency set");
            return 0;
        }
        completion_word = (_Atomic u64 *)(uintptr_t)a->completion;
        error_word = (_Atomic u64 *)(uintptr_t)a->errors;
        gpu_word = (_Atomic u64 *)(uintptr_t)a->gpu_ns;
        a->max_buffer = device.maxBufferLength;
        a->working_set = device.recommendedMaxWorkingSetSize;
        a->unified = device.hasUnifiedMemory;
        a->max_samplers = device.maxArgumentBufferSamplerCount;
        strncpy(a->name, device.name.UTF8String, sizeof(a->name) - 1);
        a->ok = 1;
    }
    return 0;
}

// 1: nothing; the cost of a call.
// Tried on 2 December: asking macOS for the user-interactive class on the title's threads
// from here (`pthread_set_qos_class_self_np`) is refused under Wine ("Operation not permitted").
static NTSTATUS nop(void *p)
{
    (void)p;
    return 0;
}

// winemac's table for D3DMetal (winemac.drv/d3dmetal.c): its first ten
// entries. client_cocoa_view is at offset 24 of the window data.
struct macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *hwnd);
    void (*release_win_data)(void *data);
    void *(*get_cocoa_window)(void *hwnd, int require_on_screen);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *device);
    void *(*view_create_metal_view)(void *view, void *device);
    void *(*view_get_metal_layer)(void *metal_view);
    void (*view_release_metal_view)(void *metal_view);
    void (*on_main_thread)(dispatch_block_t block);
};
static struct macdrv_functions *macdrv;
static CAMetalLayer *layer;
static void *metal_view;

// The layer's size in pixels from its bounds, on the main thread; set as
// its drawable size when it differs (the window was resized).
static CGSize fit_layer(void)
{
    __block CGSize size;
    macdrv->on_main_thread(^{
        CGSize points = layer.bounds.size;
        CGFloat scale = layer.contentsScale;
        CGSize pixels = CGSizeMake(points.width * scale, points.height * scale);
        if (pixels.width >= 1 && pixels.height >= 1 && !CGSizeEqualToSize(pixels, layer.drawableSize))
            layer.drawableSize = pixels;
        size = layer.drawableSize;
    });
    return size;
}

// 2: a Metal layer on window `hwnd`'s client area, through winemac.
struct layer_args { u64 hwnd, ok, width, height; char err[128]; };
static NTSTATUS make_layer(void *p)
{
    struct layer_args *a = p;
    @autoreleasepool {
        if (!device) {
            SAY(a->err, "no device yet");
            return 0;
        }
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) {
            SAY(a->err, "winemac's macdrv_functions not found");
            return 0;
        }
        if (!layer) {
            void *data = macdrv->get_win_data((void *)a->hwnd);
            if (!data) {
                SAY(a->err, "no winemac data for the window");
                return 0;
            }
            void *view = *(void **)((char *)data + 24);
            metal_view = view ? macdrv->view_create_metal_view(view, (__bridge void *)device) : NULL;
            layer = metal_view ? (__bridge CAMetalLayer *)macdrv->view_get_metal_layer(metal_view) : nil;
            macdrv->release_win_data(data);
            if (!layer) {
                SAY(a->err, view ? "no Metal layer on the window's view" : "the window has no view yet");
                return 0;
            }
            macdrv->on_main_thread(^{
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                // `METAL_HIDPI=1` (off by default): the drawable takes the
                // display's own pixels. Wine's window is in points, so on a HiDPI
                // display the layer is half the panel's size each way and the
                // system doubles it; with this the layer's scale is the display
                // mode's, and a picture larger than the window in points
                // (`OUTPUT`, the Series X profile) keeps its pixels.
                const char *hidpi = getenv("METAL_HIDPI");
                if (hidpi && hidpi[0] && strcmp(hidpi, "0") != 0) {
                    CGDisplayModeRef mode = CGDisplayCopyDisplayMode(CGMainDisplayID());
                    if (mode) {
                        size_t points = CGDisplayModeGetWidth(mode), pixels = CGDisplayModeGetPixelWidth(mode);
                        if (points && pixels > points) layer.contentsScale = (CGFloat)pixels / (CGFloat)points;
                        CGDisplayModeRelease(mode);
                    }
                    fprintf(stderr, "gdkrt_metal: METAL_HIDPI: layer scale %.2f\n", layer.contentsScale);
                }
            });
        }
        CGSize size = fit_layer();
        a->width = size.width;
        a->height = size.height;
        a->ok = 1;
    }
    return 0;
}

// The present pass: a full-screen triangle that samples the plane at the
// nearest texel centre for each drawable pixel (composite.rs's rule), plus
// an optional live FPS HUD pill (disable with METAL_FPS_OVERLAY=0).
static id<MTLRenderPipelineState> present_pipeline, overlay_pipeline, fps_hud_pipeline;
struct fps_hud_uniform {
    float rect[4];
    float inv_target[4];
    float color[4];
    uint32_t count, fps_chars, pad0, pad1;
    uint8_t chars[32];
};
static NSString *const PRESENT_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V present_vertex(uint id [[vertex_id]]) {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    V v; v.position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); v.uv = uv; return v;\n"
    "}\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    return float4(plane.read(at).rgb, 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    return plane.read(at);\n"
    "}\n"
    // `METAL_PRESENT_FILTER=linear` (off by default; from macbox-gdk f1bae746): the
    // plane is sampled with a linear filter, not at the nearest texel centre. The same
    // picture where the drawable is the plane's size; where it is not (a 1920x1080 picture
    // in a 1858x1012 window) no row or column of the picture is dropped or doubled.
    "fragment float4 present_fragment_linear(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return float4(plane.sample(s, v.uv).rgb, 1);\n"
    "}\n"
    "fragment float4 overlay_fragment_linear(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return plane.sample(s, v.uv);\n"
    "}\n"
    "struct FpsHud {\n"
    "    float4 rect;\n"
    "    float4 inv_target;\n"
    "    float4 color;\n"
    "    uint count, fps_chars, pad0, pad1;\n"
    "    uchar chars[32];\n"
    "};\n"
    "constant uchar kHudGlyphs[19][7] = {\n"
    "    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},\n" // 0
    "    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},\n" // 1
    "    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},\n" // 2
    "    {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E},\n" // 3
    "    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},\n" // 4
    "    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},\n" // 5
    "    {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E},\n" // 6
    "    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},\n" // 7
    "    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},\n" // 8
    "    {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E},\n" // 9
    "    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},\n" // 10: .
    "    {0x00,0x00,0x00,0x00,0x00,0x00,0x00},\n" // 11: space
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},\n" // 12: F
    "    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},\n" // 13: P
    "    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},\n" // 14: S
    "    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11},\n" // 15: m
    "    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E},\n" // 16: s
    "    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},\n" // 17: -
    "    {0x00,0x00,0x00,0x04,0x00,0x00,0x00},\n" // 18: dot sep
    "};\n"
    "static inline bool hud_hit(int2 gp, constant FpsHud &h, thread uint &ci_out) {\n"
    "    if (gp.x < 0 || gp.y < 0 || gp.y >= 7) return false;\n"
    "    uint ci = uint(gp.x) / 6u;\n"
    "    uint gx = uint(gp.x) % 6u;\n"
    "    if (ci >= h.count || gx >= 5u) return false;\n"
    "    uchar g = h.chars[ci];\n"
    "    if (g >= 19u) return false;\n"
    "    ci_out = ci;\n"
    "    return ((kHudGlyphs[g][gp.y] >> (4u - gx)) & 1u) != 0u;\n"
    "}\n"
    "vertex V fps_hud_vertex(uint id [[vertex_id]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
    "    float2 k = c[id];\n"
    "    float2 px = h.rect.xy + k * h.rect.zw;\n"
    "    float2 ndc = float2(px.x * h.inv_target.x * 2.0 - 1.0, 1.0 - px.y * h.inv_target.y * 2.0);\n"
    "    V o; o.position = float4(ndc, 0.0, 1.0); o.uv = k * h.rect.zw; return o;\n"
    "}\n"
    "fragment float4 fps_hud_fragment(V v [[stage_in]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    float sc = h.inv_target.z;\n"
    "    float radius = 3.5 * sc;\n"
    "    float2 half_sz = h.rect.zw * 0.5;\n"
    "    float2 q = abs(v.uv - half_sz) - (half_sz - radius);\n"
    "    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;\n"
    "    if (d > 0.5) discard_fragment();\n"
    "    float edge_a = clamp(0.5 - d, 0.0, 1.0);\n"
    "    float border = smoothstep(-1.5, -0.5, d);\n"
    "    float4 bg = mix(float4(0.05, 0.07, 0.10, 0.76), float4(1.0, 1.0, 1.0, 0.24), border);\n"
    "    bg.a *= edge_a;\n"
    "    int2 gp = int2(floor((v.uv - float2(5.0 * sc, 3.0 * sc)) / sc));\n"
    "    uint ci = 0;\n"
    "    if (hud_hit(gp, h, ci)) {\n"
    "        float3 fg = (ci < h.fps_chars) ? h.color.rgb : float3(0.86, 0.90, 0.94);\n"
    "        return float4(fg, 0.98 * edge_a);\n"
    "    }\n"
    "    uint sci = 0;\n"
    "    if (hud_hit(gp - int2(1, 1), h, sci)) {\n"
    "        return float4(0.0, 0.0, 0.0, 0.85 * edge_a);\n"
    "    }\n"
    "    return bg;\n"
    "}\n";

static int fps_overlay_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("METAL_FPS_OVERLAY");
        on = (!e || strcmp(e, "0") != 0) ? 1 : 0;
    }
    return on;
}

static uint8_t hud_char_code(char ch)
{
    if (ch >= '0' && ch <= '9') return (uint8_t)(ch - '0');
    switch (ch) {
    case '.': return 10;
    case ' ': return 11;
    case 'F': return 12;
    case 'P': return 13;
    case 'S': return 14;
    case 'm': return 15;
    case 's': return 16;
    case '-': return 17;
    case '|': return 18;
    default:  return 11;
    }
}

static void fill_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h)
{
    static u64 ts[64];
    static int head = 0, count = 0;
    static double disp_fps = -1.0, disp_ms = -1.0;
    static u64 last_update = 0;

    u64 now = now_ns();
    ts[head] = now;
    head = (head + 1) & 63;
    if (count < 64) count++;

    if (count >= 2 && (last_update == 0 || now - last_update >= 200000000ull)) {
        // Walk back up to ~500 ms (at least 2 samples) for a smooth live reading.
        int n = 1;
        u64 oldest = now;
        for (int i = 1; i < count; i++) {
            u64 t = ts[(head - 1 - i) & 63];
            if (now - t > 500000000ull && n >= 2) break;
            oldest = t;
            n++;
        }
        if (n >= 2 && now > oldest) {
            double dt = (double)(now - oldest) * 1e-9;
            disp_fps = (double)(n - 1) / dt;
            disp_ms = (disp_fps > 0.01) ? (1000.0 / disp_fps) : 999.9;
            last_update = now;
        }
    }

    char buf[32];
    int fps_len = 8;
    if (disp_fps >= 0.0) {
        double f = disp_fps > 999.9 ? 999.9 : disp_fps;
        double m = disp_ms > 999.9 ? 999.9 : disp_ms;
        snprintf(buf, sizeof(buf), "%4.1f FPS | %4.1f ms", f, m);
    } else {
        snprintf(buf, sizeof(buf), "--.- FPS | --.- ms");
    }

    memset(hud, 0, sizeof(*hud));
    uint32_t len = (uint32_t)strlen(buf);
    if (len > 32) len = 32;
    for (uint32_t i = 0; i < len; i++) hud->chars[i] = hud_char_code(buf[i]);
    hud->count = len;
    hud->fps_chars = (uint32_t)fps_len;

    float sc = (target_h >= 1200.0f) ? 4.0f : ((target_h >= 800.0f) ? 3.0f : 2.0f);
    float box_w = ((float)(len * 6u - 1u) + 10.0f) * sc;
    float box_h = (7.0f + 6.0f) * sc;
    float margin = 6.0f * sc;
    hud->rect[0] = margin;
    hud->rect[1] = margin;
    hud->rect[2] = box_w;
    hud->rect[3] = box_h;
    hud->inv_target[0] = target_w > 0.0f ? (1.0f / target_w) : 0.0f;
    hud->inv_target[1] = target_h > 0.0f ? (1.0f / target_h) : 0.0f;
    hud->inv_target[2] = sc;
    hud->inv_target[3] = 0.0f;

    if (disp_fps < 0.0 || disp_fps >= 28.0) {
        hud->color[0] = 0.35f; hud->color[1] = 0.96f; hud->color[2] = 0.55f; hud->color[3] = 1.0f;
    } else if (disp_fps >= 20.0) {
        hud->color[0] = 1.00f; hud->color[1] = 0.82f; hud->color[2] = 0.25f; hud->color[3] = 1.0f;
    } else {
        hud->color[0] = 1.00f; hud->color[1] = 0.38f; hud->color[2] = 0.35f; hud->color[3] = 1.0f;
    }
}

static int present_linear(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("METAL_PRESENT_FILTER");
        on = v && strcmp(v, "linear") == 0;
        if (on) fprintf(stderr, "gdkrt_metal: METAL_PRESENT_FILTER=linear: the picture is sampled with a linear filter\n");
    }
    return on;
}

// `METAL_PRESENT_FIT=1` (off by default; from macbox-gdk f1bae746): the picture keeps
// its own shape in the drawable, centred, with black beside or above and below it, where
// by default it is stretched to the drawable's shape.
static int present_fit(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("METAL_PRESENT_FIT");
        on = v && strcmp(v, "1") == 0;
    }
    return on;
}

static id<MTLRenderPipelineState> make_present_pipeline(void)
{
    if (present_pipeline) return present_pipeline;
    NSError *e = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:PRESENT_SOURCE options:nil error:&e];
    if (!library) {
        fprintf(stderr, "gdkrt_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [library newFunctionWithName:present_linear() ? @"present_fragment_linear" : @"present_fragment"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // The overlay plane over it: lerp by the overlay's alpha (composite.rs).
    d.fragmentFunction = [library newFunctionWithName:present_linear() ? @"overlay_fragment_linear" : @"overlay_fragment"];
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    overlay_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // Live FPS HUD overlay (drawn on top of game & UI overlay).
    d.vertexFunction = [library newFunctionWithName:@"fps_hud_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"fps_hud_fragment"];
    fps_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    return present_pipeline;
}

// 3: presents frame `frame`: texture `texture` scaled to the drawable, or a
// clear to a colour that moves with the frame number when it is 0. The
// present is committed behind everything submitted before it. `cpu_ns` is
// the time in this call, `waited_ns` the part of it spent waiting for a
// drawable. Every `refit` frames the drawable size follows the window.
struct present_args { u64 frame, refit, texture, overlay, ok, width, height, cpu_ns, waited_ns, depth, motion; };
// `METAL_DUMP=<folder>` (outside the repository; off by default): the presented
// plane, as the title made it and before it is scaled to the window, is written there as a
// binary PPM every `METAL_DUMP_EVERY` seconds (30), named by the seconds since the first
// one. For looking at the picture of a run nobody watches: it does not need the screen.
static const char *dump_dir(void)
{
    static const char *dir;
    static int asked;
    if (!asked) { asked = 1; const char *v = getenv("METAL_DUMP"); dir = v && v[0] ? strdup(v) : NULL; }
    return dir;
}
// `tag` goes into the file's name; `again`: with the seconds of the dump made last, whatever
// the time (the pictures that belong with it: FRAME_GEN's generated frame and the
// title's next). Whether a file will be written.
static int dump_plane(id<MTLCommandBuffer> commands, id<MTLTexture> src, const char *tag, int again)
{
    static u64 every_ns, first_ns, next_ns, from_ns;
    static unsigned last_seconds;
    if (!every_ns) {
        const char *v = getenv("METAL_DUMP_EVERY");
        double s = v ? atof(v) : 0;
        every_ns = (u64)((s >= 0.04 ? s : 30.0) * 1e9);
        // `METAL_DUMP_FROM=<seconds>`: no dump before that long after the first present.
        v = getenv("METAL_DUMP_FROM");
        from_ns = (u64)((v && atof(v) > 0 ? atof(v) : 0) * 1e9);
        first_ns = now_ns();
    }
    u64 now = now_ns();
    if ((!again && (now < next_ns || now - first_ns < from_ns)) || !src) return 0;
    int bpp = 0, kind = 0;
    switch (src.pixelFormat) {
    case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB: bpp = 4; kind = 1; break;
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: bpp = 4; kind = 2; break;
    case MTLPixelFormatRGB10A2Unorm: bpp = 4; kind = 3; break;
    case MTLPixelFormatBGR10A2Unorm: bpp = 4; kind = 4; break;
    default: break;
    }
    if (!bpp) {
        static int said;
        if (!said++) fprintf(stderr, "gdkrt_metal: METAL_DUMP: no dump of pixel format %lu\n", (unsigned long)src.pixelFormat);
        return 0;
    }
    if (!again) next_ns = now + every_ns;
    NSUInteger w = src.width, h = src.height;
    id<MTLBuffer> buffer = [device newBufferWithLength:w * h * bpp options:MTLResourceStorageModeShared];
    if (!buffer) return 0;
    id<MTLBlitCommandEncoder> copy = [commands blitCommandEncoder];
    [copy waitForFence:fence];
    [copy copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                 toBuffer:buffer destinationOffset:0 destinationBytesPerRow:w * bpp destinationBytesPerImage:w * h * bpp];
    [copy updateFence:fence];
    [copy endEncoding];
    unsigned seconds = again ? last_seconds : (unsigned)((now - first_ns) / 1000000000ull);
    last_seconds = seconds;
    char name[64];
    static unsigned same_second, numbered;
    if (!again) { numbered = seconds == same_second ? numbered + 1 : 0; same_second = seconds; }
    if (every_ns < 1000000000ull) snprintf(name, sizeof(name), "frame-%05u.%02u%s.ppm", seconds, numbered, tag);
    else snprintf(name, sizeof(name), "frame-%05u%s.ppm", seconds, tag);
    NSString *file = [NSString stringWithUTF8String:name];
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted) return;
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", dump_dir(), file.UTF8String);
        FILE *f = fopen(path, "wb");
        if (!f) return;
        fprintf(f, "P6\n%lu %lu\n255\n", (unsigned long)w, (unsigned long)h);
        const uint8_t *px = buffer.contents;
        uint8_t *row = malloc(w * 3);
        for (NSUInteger y = 0; y < h && row; y++) {
            for (NSUInteger x = 0; x < w; x++) {
                const uint8_t *q = px + (y * w + x) * 4;
                uint32_t v; memcpy(&v, q, 4);
                uint8_t *o = row + x * 3;
                if (kind == 1) { o[0] = q[2]; o[1] = q[1]; o[2] = q[0]; }
                else if (kind == 2) { o[0] = q[0]; o[1] = q[1]; o[2] = q[2]; }
                else if (kind == 3) { o[0] = (v & 0x3ff) >> 2; o[1] = (v >> 10 & 0x3ff) >> 2; o[2] = (v >> 20 & 0x3ff) >> 2; }
                else { o[2] = (v & 0x3ff) >> 2; o[1] = (v >> 10 & 0x3ff) >> 2; o[0] = (v >> 20 & 0x3ff) >> 2; }
            }
            fwrite(row, 3, w, f);
        }
        free(row);
        fclose(f);
    }];
    return 1;
}

// FRAME_GEN=1 (off by default; crates/gdkrt-gpu/src/frame_gen.rs): between two of
// the title's frames one made by MetalFX's frame interpolator (macOS 26) is shown. A present
// that comes with the frame's depth and motion vectors makes the frame between the plane
// shown last and its own; that one is shown first and its own plane half a frame later (the
// presenter below). The overlay (the subtitles' plane) is laid over both, so it is never
// interpolated. The interpolator waits for and updates the library's fence like every encoder.
//   FRAME_GEN_MV=<x>,<y>   what a motion vector is multiplied by to give pixels of
//                                  the depth's size pointing at where the pixel was (1,1)
//   FRAME_GEN_FOV=<deg>    the vertical field of view (50)
//   FRAME_GEN_PLANES=<near>,<far>   (0.15,10000)
//   FRAME_GEN_DEPTH=forward         the depth is 0 near (reversed: 0 far)
//   FRAME_GEN_AFTER=<n>    frames after a reset before one is shown (2)
static int frame_gen = -1;
static id fg_interpolator;
static id<MTLTexture> fg_out, fg_prev;
static NSUInteger fg_size[4];
static MTLPixelFormat fg_formats[3];
static int fg_own_prev, fg_since_reset, fg_after = 2, fg_forward;
static float fg_mv[2] = {1, 1}, fg_fov = 50, fg_planes[2] = {0.15f, 10000};
static u64 fg_last_ns, fg_made;

static int frame_gen_on(void)
{
    if (frame_gen < 0) {
        const char *v = getenv("FRAME_GEN");
        frame_gen = v && atoi(v) > 0;
        if (frame_gen) {
            if ((v = getenv("FRAME_GEN_MV"))) sscanf(v, "%f,%f", &fg_mv[0], &fg_mv[1]);
            if ((v = getenv("FRAME_GEN_FOV")) && atof(v) > 1) fg_fov = (float)atof(v);
            if ((v = getenv("FRAME_GEN_PLANES"))) sscanf(v, "%f,%f", &fg_planes[0], &fg_planes[1]);
            if ((v = getenv("FRAME_GEN_DEPTH"))) fg_forward = strcmp(v, "forward") == 0;
            if ((v = getenv("FRAME_GEN_AFTER"))) fg_after = atoi(v);
            int able = 0;
            if (@available(macOS 26.0, *)) able = [MTLFXFrameInterpolatorDescriptor supportsDevice:device];
            if (!able) {
                fprintf(stderr, "gdkrt_metal: FRAME_GEN: MetalFX's frame interpolator is not available here (macOS 26 and a GPU it supports)\n");
                frame_gen = 0;
            }
        }
    }
    return frame_gen;
}

// The interpolator for these textures, made anew when their sizes or formats change.
static int frame_gen_ready(id<MTLTexture> world, id<MTLTexture> depth, id<MTLTexture> motion)
{
    if (@available(macOS 26.0, *)) {
        if (fg_interpolator && fg_size[0] == world.width && fg_size[1] == world.height && fg_size[2] == depth.width && fg_size[3] == depth.height
            && fg_formats[0] == world.pixelFormat && fg_formats[1] == depth.pixelFormat && fg_formats[2] == motion.pixelFormat)
            return 1;
        if (motion.width != depth.width || motion.height != depth.height) return 0;
        MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
        d.colorTextureFormat = world.pixelFormat;
        d.outputTextureFormat = world.pixelFormat;
        d.depthTextureFormat = depth.pixelFormat;
        d.motionTextureFormat = motion.pixelFormat;
        d.inputWidth = depth.width; d.inputHeight = depth.height;
        d.outputWidth = world.width; d.outputHeight = world.height;
        // macOS 27: the interpolator keeps the picture before itself; before, a copy of ours.
        fg_own_prev = 1;
        if ([d respondsToSelector:@selector(setRequiresPrevColorTexture:)]) {
            if (@available(macOS 27.0, *)) { d.requiresPrevColorTexture = NO; fg_own_prev = 0; }
        }
        id<MTLFXFrameInterpolator> made = [d newFrameInterpolatorWithDevice:device];
        fg_interpolator = made;
        fg_out = fg_prev = nil;
        if (!made) {
            fprintf(stderr, "gdkrt_metal: FRAME_GEN: no interpolator for colour %lu, depth %lu, motion %lu\n",
                    (unsigned long)world.pixelFormat, (unsigned long)depth.pixelFormat, (unsigned long)motion.pixelFormat);
            return 0;
        }
        MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:world.pixelFormat width:world.width height:world.height mipmapped:NO];
        t.storageMode = MTLStorageModePrivate;
        t.usage = made.outputTextureUsage | MTLTextureUsageShaderRead;
        fg_out = [device newTextureWithDescriptor:t];
        if (fg_own_prev) {
            t.usage = made.colorTextureUsage | MTLTextureUsageShaderRead;
            fg_prev = [device newTextureWithDescriptor:t];
        }
        fg_size[0] = world.width; fg_size[1] = world.height; fg_size[2] = depth.width; fg_size[3] = depth.height;
        fg_formats[0] = world.pixelFormat; fg_formats[1] = depth.pixelFormat; fg_formats[2] = motion.pixelFormat;
        fg_since_reset = 0;
        fprintf(stderr, "gdkrt_metal: FRAME_GEN: interpolating %lux%lu (format %lu) with depth (format %lu) and motion vectors (format %lu) of %lux%lu; motion scale %g,%g, field of view %g, planes %g to %g, depth %s\n",
                (unsigned long)world.width, (unsigned long)world.height, (unsigned long)world.pixelFormat, (unsigned long)depth.pixelFormat,
                (unsigned long)motion.pixelFormat, (unsigned long)depth.width, (unsigned long)depth.height, fg_mv[0], fg_mv[1], fg_fov, fg_planes[0], fg_planes[1],
                fg_forward ? "forward" : "reversed");
        return fg_out != nil;
    }
    return 0;
}

// Draws `plane` with the overlay into `target`, in `commands`; with `hud` the frame-rate
// display over it. `fenced`: the planes are the title's (untracked), so the pass waits for
// and updates the fence, and is encoded and committed under the submit lock.
static void draw_plane(id<MTLCommandBuffer> commands, id<MTLTexture> target, id<MTLTexture> plane, u64 overlay, u64 frame, int fenced, int hud)
{
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderPipelineState> pipeline = plane ? make_present_pipeline() : nil;
    if (!pipeline && fps_overlay_enabled()) make_present_pipeline();
    MTLViewport fit = { 0, 0, (double)target.width, (double)target.height, 0, 1 };
    int fitted = 0;
    if (pipeline && present_fit() && plane.width && plane.height) {
        double scale = fmin(fit.width / (double)plane.width, fit.height / (double)plane.height);
        double w = fmin(floor((double)plane.width * scale + 0.5), fit.width), h = fmin(floor((double)plane.height * scale + 0.5), fit.height);
        if (w >= 1 && h >= 1 && (fit.width - w > 1.5 || fit.height - h > 1.5)) {
            fit.originX = floor((fit.width - w) * 0.5);
            fit.originY = floor((fit.height - h) * 0.5);
            fit.width = w;
            fit.height = h;
            fitted = 1;
        }
    }
    if (pipeline && fitted) {
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    } else if (pipeline) {
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    } else {
        double f = (double)(frame % 240) / 240.0;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
    }
    id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
    // After every encoder submitted before it, and before the next frame
    // overwrites the presented texture (all untracked).
    if (fenced) [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
    if (fitted) [encoder setViewport:fit];
    if (pipeline) {
        [encoder setRenderPipelineState:pipeline];
        [encoder setFragmentTexture:plane atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (overlay && overlay_pipeline) {
            [encoder setRenderPipelineState:overlay_pipeline];
            [encoder setFragmentTexture:OBJ(overlay) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
    }
    if (hud && fps_overlay_enabled() && fps_hud_pipeline) {
        struct fps_hud_uniform u;
        fill_fps_hud(&u, (float)fit.width, (float)fit.height);
        [encoder setRenderPipelineState:fps_hud_pipeline];
        [encoder setVertexBytes:&u length:sizeof(u) atIndex:0];
        [encoder setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
    if (fenced) [encoder updateFence:fence afterStages:MTLRenderStageFragment];
    [encoder endEncoding];
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusError) {
            static _Atomic u64 psaid;
            if (atomic_fetch_add(&psaid, 1) < 4)
                fprintf(stderr, "gdkrt_metal: present command buffer failed: code %ld, %s\n",
                        (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
        }
    }];
}

// FRAME_GEN's presenter. Two presents a frame do not fit the layer's three drawables
// from the submit thread: a drawable is taken when the frame is encoded and comes back a
// frame of GPU time and a refresh or two later, so the second `nextDrawable` waited for the
// display every frame (33 to 47 ms on a 60 Hz display on 1 December, and the title's rate
// fell to 20). So with the switch on the submit thread draws both pictures, as they will be
// shown, into textures of the library's own (tracked, the drawable's size) and a thread of
// its own takes the drawables, copies them in and presents them: only it waits for the display.
//   FRAME_GEN_HZ=<n>   the display's refresh rate, when the main display's is not it
#define FG_SLOTS 3
static id<MTLTexture> fg_slot_made[FG_SLOTS], fg_slot_real[FG_SLOTS];
static int fg_slot_state[FG_SLOTS]; // 0 free, 1 waiting, 2 being shown, 3 being drawn
static NSUInteger fg_slot_size[2];
struct fg_entry { int slot, made; double hold; u64 frame; };
static struct fg_entry fg_queue[FG_SLOTS];
static int fg_queued;
static pthread_mutex_t fg_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t fg_wake = PTHREAD_COND_INITIALIZER;
static int fg_thread_up;
static double fg_period = 1.0 / 60;
// What the display showed, from the drawables' presented times: [0] a made frame after the
// title's before it, [1] the title's frame after the made one.
static os_unfair_lock fg_shown_lock = OS_UNFAIR_LOCK_INIT;
static double fg_shown_last, fg_gap_sum[2], fg_gap_min[2], fg_gap_max[2];
static u64 fg_gap_n[2], fg_not_shown, fg_dropped, fg_wait_ns, fg_wait_max_ns, fg_shown_frames;

static void fg_note_shown(id<CAMetalDrawable> drawable, int kind)
{
    [drawable addPresentedHandler:^(id<MTLDrawable> shown) {
        CFTimeInterval at = shown.presentedTime;
        os_unfair_lock_lock(&fg_shown_lock);
        if (at <= 0) fg_not_shown++;
        else {
            if (kind < 2 && fg_shown_last > 0 && at > fg_shown_last) {
                double gap = at - fg_shown_last;
                if (!fg_gap_n[kind] || gap < fg_gap_min[kind]) fg_gap_min[kind] = gap;
                if (gap > fg_gap_max[kind]) fg_gap_max[kind] = gap;
                fg_gap_sum[kind] += gap;
                fg_gap_n[kind]++;
            }
            fg_shown_last = at;
        }
        os_unfair_lock_unlock(&fg_shown_lock);
    }];
}

static void fg_report(void)
{
    os_unfair_lock_lock(&fg_shown_lock);
    double sum[2] = {fg_gap_sum[0], fg_gap_sum[1]}, lo[2] = {fg_gap_min[0], fg_gap_min[1]}, hi[2] = {fg_gap_max[0], fg_gap_max[1]};
    u64 n[2] = {fg_gap_n[0], fg_gap_n[1]}, lost = fg_not_shown;
    fg_gap_sum[0] = fg_gap_sum[1] = fg_gap_max[0] = fg_gap_max[1] = 0;
    fg_gap_n[0] = fg_gap_n[1] = fg_not_shown = 0;
    os_unfair_lock_unlock(&fg_shown_lock);
    pthread_mutex_lock(&fg_lock);
    u64 dropped = fg_dropped, frames = fg_shown_frames, waited = fg_wait_ns, longest = fg_wait_max_ns;
    fg_dropped = fg_shown_frames = fg_wait_ns = fg_wait_max_ns = 0;
    pthread_mutex_unlock(&fg_lock);
    fprintf(stderr, "gdkrt_metal: FRAME_GEN shown: %llu frames; a made frame %.1f ms after the title's before it (%.1f to %.1f, %llu), "
            "the title's %.1f ms after the made one (%.1f to %.1f, %llu); %llu not shown, %llu dropped; the presenter waited %.1f ms a frame for drawables (longest %.1f)\n",
            frames, n[0] ? sum[0] / n[0] * 1e3 : 0, lo[0] * 1e3, hi[0] * 1e3, n[0], n[1] ? sum[1] / n[1] * 1e3 : 0, lo[1] * 1e3, hi[1] * 1e3, n[1],
            lost, dropped, frames ? (double)waited / frames * 1e-6 : 0, (double)longest * 1e-6);
}

static void *fg_presenter(void *unused)
{
    pthread_setname_np("gdkrt frame gen presenter");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    u64 reported = now_ns();
    for (;;) {
        id<MTLTexture> made = nil, real = nil;
        struct fg_entry e;
        pthread_mutex_lock(&fg_lock);
        while (!fg_queued) pthread_cond_wait(&fg_wake, &fg_lock);
        e = fg_queue[0];
        for (int i = 1; i < fg_queued; i++) fg_queue[i - 1] = fg_queue[i];
        fg_queued--;
        fg_slot_state[e.slot] = 2;
        if (e.made) made = fg_slot_made[e.slot];
        real = fg_slot_real[e.slot];
        pthread_mutex_unlock(&fg_lock);
        u64 waited = 0;
        @autoreleasepool {
            int shown = 0;
            if (made) {
                u64 asked = now_ns();
                id<CAMetalDrawable> drawable = [layer nextDrawable];
                waited += now_ns() - asked;
                if (drawable && drawable.texture.width == made.width && drawable.texture.height == made.height) {
                    id<MTLCommandBuffer> commands = [queue commandBuffer];
                    draw_plane(commands, drawable.texture, made, 0, e.frame, 0, 1);
                    fg_note_shown(drawable, 0);
                    [commands presentDrawable:drawable];
                    [commands commit];
                    shown = 1;
                }
            }
            u64 asked = now_ns();
            id<CAMetalDrawable> drawable = real ? [layer nextDrawable] : nil;
            waited += now_ns() - asked;
            if (drawable) {
                id<MTLCommandBuffer> commands = [queue commandBuffer];
                // A plane of another size than the drawable (the window was just resized) is
                // scaled like any plane.
                draw_plane(commands, drawable.texture, real, 0, e.frame, 0, 1);
                fg_note_shown(drawable, shown ? 1 : 2);
                // The title's own frame half a frame after the one made before it.
                if (shown) [commands presentDrawable:drawable afterMinimumDuration:e.hold];
                else [commands presentDrawable:drawable];
                [commands commit];
            }
        }
        pthread_mutex_lock(&fg_lock);
        if (fg_slot_state[e.slot] == 2) fg_slot_state[e.slot] = 0;
        fg_shown_frames++;
        fg_wait_ns += waited;
        if (waited > fg_wait_max_ns) fg_wait_max_ns = waited;
        pthread_mutex_unlock(&fg_lock);
        if (now_ns() - reported > 20000000000ull) { reported = now_ns(); fg_report(); }
    }
    return NULL;
}

// A slot to draw a frame's pictures into, its textures of the drawable's size; -1 when there
// is no layer size yet. When the presenter is behind, the frame waiting longest gives way.
static int fg_take_slot(void)
{
    CGSize size = layer.drawableSize;
    NSUInteger w = (NSUInteger)size.width, h = (NSUInteger)size.height;
    if (w < 1 || h < 1) return -1;
    int slot = -1;
    pthread_mutex_lock(&fg_lock);
    if (!fg_thread_up) {
        const char *v = getenv("FRAME_GEN_HZ");
        double hz = v ? atof(v) : 0;
        if (hz < 20) {
            CGDisplayModeRef mode = CGDisplayCopyDisplayMode(CGMainDisplayID());
            if (mode) { hz = CGDisplayModeGetRefreshRate(mode); CGDisplayModeRelease(mode); }
        }
        if (hz < 20 || hz > 480) hz = 60;
        fg_period = 1.0 / hz;
        pthread_t thread;
        fg_thread_up = pthread_create(&thread, NULL, fg_presenter, NULL) == 0;
        if (fg_thread_up) pthread_detach(thread);
        fprintf(stderr, "gdkrt_metal: FRAME_GEN: %s; the display refreshes at %.0f Hz\n",
                fg_thread_up ? "frames are presented from a thread of their own" : "no presenter thread", hz);
    }
    if (fg_thread_up) {
        if (fg_slot_size[0] != w || fg_slot_size[1] != h) {
            // New textures; the frames waiting were drawn for the old size.
            for (int i = 0; i < fg_queued; i++) fg_slot_state[fg_queue[i].slot] = 0;
            fg_queued = 0;
            MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
            t.storageMode = MTLStorageModePrivate;
            t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            for (int i = 0; i < FG_SLOTS; i++) {
                fg_slot_made[i] = [device newTextureWithDescriptor:t];
                fg_slot_real[i] = [device newTextureWithDescriptor:t];
                if (fg_slot_state[i] != 2) fg_slot_state[i] = 0;
            }
            fg_slot_size[0] = w; fg_slot_size[1] = h;
        }
        for (int i = 0; i < FG_SLOTS && slot < 0; i++)
            if (fg_slot_state[i] == 0) slot = i;
        if (slot < 0 && fg_queued) {
            slot = fg_queue[0].slot;
            for (int i = 1; i < fg_queued; i++) fg_queue[i - 1] = fg_queue[i];
            fg_queued--;
            fg_dropped++;
        }
        if (slot >= 0 && !(fg_slot_made[slot] && fg_slot_real[slot])) slot = -1;
        if (slot >= 0) fg_slot_state[slot] = 3;
    }
    pthread_mutex_unlock(&fg_lock);
    return slot;
}

// The time the title's own frame is held back after the made one before it: half the usual
// time between the title's frames (the median of the last five, so a hitch does not hold the
// frame after it), as a count of refreshes, less half a refresh so that it lands on one.
static double fg_hold(double since)
{
    static double last[5];
    static int at;
    last[at++ % 5] = since;
    double sorted[5];
    int n = at < 5 ? at : 5;
    memcpy(sorted, last, sizeof(sorted));
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && sorted[j] < sorted[j - 1]; j--) { double t = sorted[j]; sorted[j] = sorted[j - 1]; sorted[j - 1] = t; }
    double usual = sorted[n / 2];
    if (usual > 1.0 / 15) usual = 1.0 / 15;
    double refreshes = floor(usual / 2 / fg_period + 0.25);
    if (refreshes < 1) refreshes = 1;
    return (refreshes - 0.5) * fg_period;
}

static NTSTATUS present(void *p)
{
    struct present_args *a = p;
    @autoreleasepool {
        if (!layer) return 0;
        u64 start = now_ns();
        if (a->refit) fit_layer();
        id<MTLTexture> world = a->texture ? OBJ(a->texture) : nil;
        // FRAME_GEN: this present makes a frame between the last plane and its own.
        int generate = world && a->depth && a->motion && frame_gen_on() && frame_gen_ready(world, OBJ(a->depth), OBJ(a->motion));
        if (!generate) fg_since_reset = 0;
        // With the switch on every frame goes through the presenter, made one or not, so
        // that they are shown in order.
        int slot = frame_gen_on() && make_present_pipeline() ? fg_take_slot() : -1;
        u64 asked = now_ns();
        id<CAMetalDrawable> drawable = slot < 0 ? [layer nextDrawable] : nil;
        a->waited_ns = now_ns() - asked;
        if (slot < 0 && !drawable) {
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        id<MTLTexture> target = slot < 0 ? drawable.texture : fg_slot_real[slot];
        // Encoded and committed under the submit lock: Metal orders a fence's
        // waits and updates as they are encoded, so a command buffer must
        // be committed in the order its fence waits were encoded, or one
        // waits for an update committed after it and the queue stalls.
        pthread_mutex_lock(&submit_lock);
        static int dump_follows;
        u64 now = now_ns();
        double since = fg_last_ns ? (double)(now - fg_last_ns) * 1e-9 : 1.0 / 30;
        if (since < 0.008) since = 0.008;
        if (since > 0.1) since = 0.1;
        fg_last_ns = now;
        int between = 0;
        if (generate && slot >= 0) {
            if (@available(macOS 26.0, *)) {
                id<MTLFXFrameInterpolator> fi = fg_interpolator;
                id<MTLCommandBuffer> made = [queue commandBuffer];
                fi.colorTexture = world;
                fi.prevColorTexture = fg_own_prev ? fg_prev : nil;
                fi.depthTexture = OBJ(a->depth);
                fi.motionTexture = OBJ(a->motion);
                fi.outputTexture = fg_out;
                fi.fence = fence;
                fi.motionVectorScaleX = fg_mv[0];
                fi.motionVectorScaleY = fg_mv[1];
                fi.deltaTime = (float)since;
                fi.nearPlane = fg_planes[0];
                fi.farPlane = fg_planes[1];
                fi.fieldOfView = fg_fov;
                fi.aspectRatio = (float)world.width / (float)world.height;
                fi.depthReversed = !fg_forward;
                fi.shouldResetHistory = fg_since_reset == 0;
                [fi encodeToCommandBuffer:made];
                if (fg_own_prev) {
                    // The plane as the next present's picture before.
                    id<MTLBlitCommandEncoder> keep = [made blitCommandEncoder];
                    [keep waitForFence:fence];
                    [keep copyFromTexture:world toTexture:fg_prev];
                    [keep updateFence:fence];
                    [keep endEncoding];
                }
                if (fg_since_reset >= fg_after) {
                    between = 1;
                    if (dump_follows && dump_dir()) dump_plane(made, fg_out, "-made", 1);
                    draw_plane(made, fg_slot_made[slot], fg_out, a->overlay, a->frame, 1, 0);
                    if (!(fg_made++ % 1800)) fprintf(stderr, "gdkrt_metal: FRAME_GEN: %llu frames made\n", fg_made);
                }
                [made commit];
                fg_since_reset++;
            }
        }
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        if (dump_dir() && world) {
            if (dump_follows) { dump_plane(commands, world, "-next", 1); dump_follows = 0; }
            else dump_follows = dump_plane(commands, world, "", 0) && frame_gen_on();
        }
        draw_plane(commands, target, world, a->overlay, a->frame, 1, slot < 0);
        if (drawable) [commands presentDrawable:drawable];
        [commands commit];
        if (slot >= 0) {
            // Both pictures are committed: the presenter's copies are ordered behind them.
            double hold = fg_hold(since);
            pthread_mutex_lock(&fg_lock);
            if (fg_slot_state[slot] == 3 && fg_queued < FG_SLOTS) {
                fg_slot_state[slot] = 1;
                fg_queue[fg_queued++] = (struct fg_entry){slot, between, hold, a->frame};
                pthread_cond_signal(&fg_wake);
            }
            pthread_mutex_unlock(&fg_lock);
        }
        os_unfair_lock_lock(&residency_lock);
        if (residency_removed >= 64 || (residency_removed > 0 && (a->frame & 31) == 0)) {
            u64 r0 = stats_enabled() ? now_ns() : 0;
            [residency commit];
            residency_added = 0;
            residency_removed = 0;
            if (stats_enabled()) {
                gstats.res_commits++;
                gstats.res_commit_ns += now_ns() - r0;
            }
        }
        os_unfair_lock_unlock(&residency_lock);
        stats_maybe_report_locked();
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
    }
    return 0;
}

// 4: wraps PE memory [va, va + len) as a shared, untracked Metal buffer with
// no copy, and makes it resident. Both ends must be page-aligned.
struct wrap_args { u64 va, len, ok, handle, gpu; };
static NTSTATUS wrap(void *p)
{
    struct wrap_args *a = p;
    @autoreleasepool {
        // Wine implements MEM_WRITE_WATCH by keeping untouched pages at Mach
        // VM_PROT_READ while VirtualQuery reports PAGE_READWRITE (and
        // VirtualProtect(PAGE_READWRITE) leaves VPROT_WRITEWATCH pages
        // VM_PROT_READ). On Apple Silicon, newBufferWithBytesNoCopy maps
        // VM_PROT_READ pages read-only in the GPU MMU, so a GPU write there
        // faults. Lift any writable-max read-only Mach subregions before
        // wrapping so every page receives a read-write GPU mapping.
        mach_vm_address_t cur = (mach_vm_address_t)a->va;
        mach_vm_address_t end = cur + (mach_vm_address_t)a->len;
        natural_t depth = 0;
        while (cur < end) {
            mach_vm_address_t reg_addr = cur;
            mach_vm_size_t reg_size = 0;
            vm_region_submap_info_data_64_t info;
            mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
            kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth,
                                                      (vm_region_recurse_info_t)&info, &count);
            if (kr != KERN_SUCCESS || reg_size == 0) break;
            if (info.is_submap) {
                depth++;
                continue;
            }
            if (reg_addr >= end) break;
            mach_vm_address_t seg_start = reg_addr > cur ? reg_addr : cur;
            mach_vm_address_t seg_end = reg_addr + reg_size;
            if (seg_end > end) seg_end = end;
            if (seg_end <= cur) break;
            if ((info.protection & VM_PROT_READ) && !(info.protection & VM_PROT_WRITE)
                && (info.max_protection & VM_PROT_WRITE)) {
                mach_vm_protect(mach_task_self(), seg_start, seg_end - seg_start, FALSE,
                                info.protection | VM_PROT_WRITE);
            }
            cur = seg_end;
            depth = 0;
        }
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                deallocator:nil];
        if (!b) {
            static _Atomic u64 refused;
            if (atomic_fetch_add(&refused, 1) < 4) {
                char why[96];
                snprintf(why, sizeof(why), "a refused wrap (va=0x%llx len=%llu)", a->va, a->len);
                say_memory(why);
            }
            return 0;
        }
        b.label = WRAP_LABEL;
        make_resident(b);
        atomic_fetch_add(&res_wrap_cnt, 1);
        atomic_fetch_add(&res_wrap_bytes, (u64)b.allocatedSize);
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->ok = 1;
    }
    return 0;
}

// 5: releases a handle (any object this library handed out); a buffer or
// texture also leaves the residency set.
static void prune_empty_tex_heaps(void);
struct release_args { u64 handle; };
static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    @autoreleasepool {
        id object = (__bridge_transfer id)(void *)(uintptr_t)a->handle;
        // Heap-backed resources stay resident via their owning MTLHeap, and
        // texture/buffer views stay resident via their parent; none of them
        // are added to or removed from the residency set individually.
        int from_heap = [object conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)object heap] != nil;
        int is_view = [object conformsToProtocol:@protocol(MTLTexture)]
            && ([(id<MTLTexture>)object parentTexture] != nil || [(id<MTLTexture>)object buffer] != nil);
        if (!from_heap && !is_view && [object conformsToProtocol:@protocol(MTLAllocation)]) {
            u64 sz = (u64)[(id<MTLAllocation>)object allocatedSize];
            if ([object conformsToProtocol:@protocol(MTLTexture)]) {
                atomic_fetch_sub(&res_stex_cnt, 1);
                atomic_fetch_sub(&res_stex_bytes, sz);
            } else if ([object conformsToProtocol:@protocol(MTLBuffer)]) {
                NSString *label = [(id<MTLBuffer>)object label];
                if (label == WRAP_LABEL || [label isEqualToString:WRAP_LABEL]) {
                    atomic_fetch_sub(&res_wrap_cnt, 1);
                    atomic_fetch_sub(&res_wrap_bytes, sz);
                } else {
                    atomic_fetch_sub(&res_sbuf_cnt, 1);
                    atomic_fetch_sub(&res_sbuf_bytes, sz);
                }
            }
            os_unfair_lock_lock(&residency_lock);
            [residency removeAllocation:object];
            residency_removed++;
            os_unfair_lock_unlock(&residency_lock);
        }
        object = nil;
        if (from_heap) {
            static _Atomic u64 heap_releases = 0;
            if ((atomic_fetch_add(&heap_releases, 1) & 63) == 63)
                prune_empty_tex_heaps();
        }
    }
    return 0;
}

// The converter's C API (Apple's Metal shader converter), loaded at run time
// from MSC_LIB. The shader's DXIL container carries its root
// signature, which the converter honours.
typedef struct IRCompiler IRCompiler;
typedef struct IRObject IRObject;
typedef struct IRError IRError;
typedef struct IRMetalLibBinary IRMetalLibBinary;
typedef struct IRShaderReflection IRShaderReflection;
static struct {
    IRCompiler *(*CompilerCreate)(void);
    void (*CompilerDestroy)(IRCompiler *);
    IRObject *(*ObjectCreateFromDXIL)(const uint8_t *, size_t, int);
    IRObject *(*CompileAndLink)(IRCompiler *, const char *, const IRObject *, IRError **);
    int (*ObjectStage)(const IRObject *);
    IRMetalLibBinary *(*LibCreate)(void);
    bool (*ObjectLib)(const IRObject *, int, IRMetalLibBinary *);
    size_t (*LibSize)(const IRMetalLibBinary *);
    size_t (*LibBytes)(const IRMetalLibBinary *, uint8_t *);
    void (*LibDestroy)(IRMetalLibBinary *);
    uint32_t (*ErrorCode)(const IRError *);
    void (*ErrorDestroy)(IRError *);
    IRShaderReflection *(*ReflCreate)(void);
    bool (*ObjectRefl)(const IRObject *, int, IRShaderReflection *);
    const char *(*ReflEntry)(const IRShaderReflection *);
    const char *(*ReflJSON)(const IRShaderReflection *);
    void (*ReflReleaseString)(const char *);
    void (*ReflDestroy)(IRShaderReflection *);
    void (*ObjectDestroy)(IRObject *);
    // Geometry emulation; may be missing (then kind 3 pipelines are refused).
    void (*EnableEmulation)(IRCompiler *, bool);
    void (*HasGeometryShader)(IRCompiler *, bool);
    void (*InputTopology)(IRCompiler *, int);
    // Dual-source blending (IRDualSourceBlendingConfiguration); may be missing.
    void (*DualSource)(IRCompiler *, int);
    // The settings D3DMetal makes (`configure`); each may be missing.
    void (*CompatibilityFlags)(IRCompiler *, uint64_t);
    void (*MinimumFamily)(IRCompiler *, int);
    void (*Yield)(IRCompiler *, bool, int, uint16_t, uint16_t);
    void (*GloballyCoherent)(IRCompiler *, bool);
    void (*FP64Emulation)(IRCompiler *, bool);
    void (*FloatToUnorm)(IRCompiler *, bool);
    void (*PayloadReadWA)(IRCompiler *, bool);
    void (*ShaderDetection)(IRCompiler *, bool);
} ir;
static pthread_mutex_t converter_lock = PTHREAD_MUTEX_INITIALIZER;

static int load_converter(char *err, size_t errlen)
{
    pthread_mutex_lock(&converter_lock);
    int ok = ir.CompilerCreate != NULL;
    if (!ok) {
        const char *path = getenv("MSC_LIB");
        void *h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        ok = h != NULL;
        if (!h) snprintf(err, errlen, "dlopen %s: %s", path ? path : "(MSC_LIB unset)", dlerror());
#define SYM(field, name) if (ok && !(*(void **)&ir.field = dlsym(h, name))) { snprintf(err, errlen, "missing %s", name); ok = 0; }
        SYM(CompilerDestroy, "IRCompilerDestroy")
        SYM(ObjectCreateFromDXIL, "IRObjectCreateFromDXIL") SYM(CompileAndLink, "IRCompilerAllocCompileAndLink")
        SYM(ObjectStage, "IRObjectGetMetalIRShaderStage") SYM(LibCreate, "IRMetalLibBinaryCreate")
        SYM(ObjectLib, "IRObjectGetMetalLibBinary") SYM(LibSize, "IRMetalLibGetBytecodeSize")
        SYM(LibBytes, "IRMetalLibGetBytecode") SYM(LibDestroy, "IRMetalLibBinaryDestroy")
        SYM(ErrorCode, "IRErrorGetCode") SYM(ErrorDestroy, "IRErrorDestroy")
        SYM(ReflCreate, "IRShaderReflectionCreate") SYM(ObjectRefl, "IRObjectGetReflection")
        SYM(ReflEntry, "IRShaderReflectionGetEntryPointFunctionName") SYM(ReflDestroy, "IRShaderReflectionDestroy")
        SYM(ReflJSON, "IRShaderReflectionCopyJSONString") SYM(ReflReleaseString, "IRShaderReflectionReleaseString")
        SYM(ObjectDestroy, "IRObjectDestroy")
        if (ok) {
            *(void **)&ir.EnableEmulation = dlsym(h, "IRCompilerEnableGeometryAndTessellationEmulation");
            *(void **)&ir.HasGeometryShader = dlsym(h, "IRCompilerSetHasGeometryShader");
            *(void **)&ir.InputTopology = dlsym(h, "IRCompilerSetInputTopology");
            *(void **)&ir.DualSource = dlsym(h, "IRCompilerSetDualSourceBlendingConfiguration");
            *(void **)&ir.CompatibilityFlags = dlsym(h, "IRCompilerSetCompatibilityFlags");
            *(void **)&ir.MinimumFamily = dlsym(h, "IRCompilerSetMinimumGPUFamily");
            // C++ entries of the converter D3DMetal ships, by their mangled names.
            *(void **)&ir.Yield = dlsym(h, "_Z21IRCompilerEnableYieldP10IRCompilerb17DXIL2AIRYieldModett");
            *(void **)&ir.GloballyCoherent = dlsym(h, "_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb");
            *(void **)&ir.FP64Emulation = dlsym(h, "_Z29IRCompilerEnableFP64EmulationP10IRCompilerb");
            *(void **)&ir.FloatToUnorm = dlsym(h, "_Z27IRCompilerPatchFloatToUnormP10IRCompilerb");
            *(void **)&ir.PayloadReadWA = dlsym(h, "_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb");
            *(void **)&ir.ShaderDetection = dlsym(h, "_Z31IRCompilerEnableShaderDetectionP10IRCompilerb");
        }
        // Last: the other calls test this one to know the table is whole.
        SYM(CompilerCreate, "IRCompilerCreate")
#undef SYM
    }
    pthread_mutex_unlock(&converter_lock);
    return ok;
}

// Configure the shader converter with bounds checks, loop yield on Apple 9/10,
// globally coherent views, FP64 emulation, and family workarounds for the
// highest GPU family supported by the device (up to Apple 10).
static void configure(IRCompiler *compiler)
{
    int family = gpu_family;
    int yield = (family == 1009 || family == 1010);
    // Bounds check 1, positions inf to NaN 2, minimum LOD clamp 4, LOD bias 8
    // (below Apple 10), position invariance 16, sample NaN to zero 32 (below
    // Apple 10), D3DMetal's 0x80 and 0x100 (below Apple 10), and 0x600.
    uint64_t flags = 1 | 2 | 4 | 16 | 0x80 | 0x600;
    // Not on Apple 9: with these an M4 Max drew flashing flat colours.
    if (family < 1010 && family != 1009) flags |= 8 | 32 | 0x100;
    if (ir.CompatibilityFlags) ir.CompatibilityFlags(compiler, flags);
    if (ir.MinimumFamily) ir.MinimumFamily(compiler, family);
    if (ir.Yield) ir.Yield(compiler, yield, yield ? 3 : 0, yield ? 128 : 0, yield ? 2048 : 0);
    if (ir.GloballyCoherent) ir.GloballyCoherent(compiler, 1);
    if (ir.FP64Emulation) ir.FP64Emulation(compiler, 1);
    if (ir.FloatToUnorm) ir.FloatToUnorm(compiler, 1);
    if (ir.PayloadReadWA) ir.PayloadReadWA(compiler, 1);
    if (ir.ShaderDetection) ir.ShaderDetection(compiler, family >= 1008);
}

// How convert() takes a program: by itself, or as one of the converter's
// geometry emulation: a vertex program feeding a geometry program (its
// object function) or the geometry program (a mesh function).
enum { PLAIN = 0, EMULATED_VERTEX = 1, EMULATED_GEOMETRY = 2 };

// The attribute index the converter gave vertex input `name` (its
// "vertex_inputs" entry's "index"), or -1 if the program reads no such input.
static long vertex_input_index(NSString *json, const char *name)
{
    const char *text = json.UTF8String;
    const char *start = text ? strstr(text, "\"vertex_inputs\":[") : NULL;
    if (!start) return -1;
    const char *end = strchr(start, ']');
    char key[64];
    snprintf(key, sizeof(key), "\"name\":\"%s\"", name);
    const char *at = strstr(start, key);
    if (!at || (end && at > end)) return -1;
    const char *object = at;
    while (object > start && *object != '{') object--;
    const char *index = strstr(object, "\"index\":");
    return index && index < at ? strtol(index + 8, NULL, 10) : -1;
}

// "name":number in a reflection's text, else `otherwise`.
static long number(NSString *json, const char *name, long otherwise)
{
    const char *text = json.UTF8String;
    char key[96];
    snprintf(key, sizeof(key), "\"%s\":", name);
    const char *at = text ? strstr(text, key) : NULL;
    long value;
    return at && sscanf(at + strlen(key), "%ld", &value) == 1 ? value : otherwise;
}

static NSString *ir_cache_key(u64 dxil, u64 len, int mode, int dual)
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t hdr[3] = {(uint32_t)mode, (uint32_t)dual, (uint32_t)gpu_family};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    CC_SHA256_Update(&ctx, (const void *)(uintptr_t)dxil, (CC_LONG)len);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[i * 2] = d[digest[i] >> 4];
        hex[i * 2 + 1] = d[digest[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = 0;
    return [NSString stringWithUTF8String:hex];
}

static void on_big_stack(void (^body)(void));

// Converts one DXIL container (carrying its root signature) to a Metal
// function; with `json`, the converter's reflection as text. The emulated
// programs are specialized with the vertex program's output size,
// `*vertex_output` (the vertex program sets it). A pixel program for
// dual-source blending (`dual`) writes its second target as the first
// target's second source. Uses an in-memory and on-disk IR cache; only
// cache misses invoke `libmetalirconverter` (on a big stack).
static id<MTLFunction> convert_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json)
{
    static const uint32_t IR_MAGIC = 0x564D4952u; // "VMIR"
    NSString *key = ir_cache_key(dxil, len, mode, dual);
    id<MTLLibrary> library = nil;
    NSString *entry = nil, *reflected = nil;

    // 1. In-memory IR cache lookup.
    os_unfair_lock_lock(&ir_cache_lock);
    NSArray *cached = ir_cache[key];
    os_unfair_lock_unlock(&ir_cache_lock);
    if (cached) {
        library = cached[0];
        entry = cached[1];
        NSString *r = cached[2];
        reflected = r.length ? r : nil;
    }

    // 2. On-disk IR cache lookup.
    NSString *file_path = (!library && ir_cache_dir) ? [ir_cache_dir stringByAppendingPathComponent:[key stringByAppendingString:@".ir"]] : nil;
    if (!library && file_path) {
        NSData *blob = [NSData dataWithContentsOfFile:file_path];
        if (blob.length >= 16) {
            const uint8_t *p = (const uint8_t *)blob.bytes;
            uint32_t h[4];
            memcpy(h, p, 16);
            if (h[0] == IR_MAGIC && (size_t)16 + h[1] + h[2] + h[3] == blob.length && h[1] > 0 && h[3] > 0) {
                NSString *e_str = [[NSString alloc] initWithBytes:p + 16 length:h[1] encoding:NSUTF8StringEncoding];
                NSString *j_str = h[2] ? [[NSString alloc] initWithBytes:p + 16 + h[1] length:h[2] encoding:NSUTF8StringEncoding] : nil;
                dispatch_data_t data = dispatch_data_create(p + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                NSError *lib_err = nil;
                id<MTLLibrary> lib = [device newLibraryWithData:data error:&lib_err];
                if (lib && e_str) {
                    library = lib;
                    entry = e_str;
                    reflected = j_str;
                    os_unfair_lock_lock(&ir_cache_lock);
                    if (ir_cache_dir && ir_cache.count >= 512) [ir_cache removeAllObjects];
                    ir_cache[key] = @[library, entry, reflected ?: @""];
                    os_unfair_lock_unlock(&ir_cache_lock);
                }
            }
        }
    }

    // 3. Cache miss: run Apple's DXIL-to-Metal-IR converter.
    if (!library) {
        if (!load_converter(err, errlen)) return nil;
        IRCompiler *compiler = ir.CompilerCreate();
        configure(compiler);
        if (dual) {
            if (!ir.DualSource) {
                snprintf(err, errlen, "this converter has no dual-source blending");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            // IRDualSourceBlendingConfigurationForceEnabled.
            ir.DualSource(compiler, 1);
        }
        if (mode != PLAIN) {
            if (!ir.EnableEmulation || !ir.HasGeometryShader || !ir.InputTopology) {
                snprintf(err, errlen, "this converter has no geometry emulation");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            ir.EnableEmulation(compiler, true);
            if (mode == EMULATED_VERTEX) {
                ir.HasGeometryShader(compiler, true);
                // Triangles: the only input the recorder feeds a geometry program.
                ir.InputTopology(compiler, 3);
            }
        }
        IRObject *in = ir.ObjectCreateFromDXIL((const uint8_t *)(uintptr_t)dxil, len, 0);
        __block IRError *e = NULL;
        __block IRObject *out = NULL;
        if (in) {
            on_big_stack(^{
                out = ir.CompileAndLink(compiler, NULL, in, &e);
            });
        }
        if (!out) {
            snprintf(err, errlen, "the converter refused it (error %u)", e ? ir.ErrorCode(e) : 0);
            if (e) ir.ErrorDestroy(e);
            if (in) ir.ObjectDestroy(in);
            ir.CompilerDestroy(compiler);
            return nil;
        }
        int stage = ir.ObjectStage(out);
        IRMetalLibBinary *lib = ir.LibCreate();
        NSMutableData *bytes = nil;
        if (ir.ObjectLib(out, stage, lib)) {
            bytes = [NSMutableData dataWithLength:ir.LibSize(lib)];
            ir.LibBytes(lib, bytes.mutableBytes);
        }
        entry = @"main";
        IRShaderReflection *r = ir.ReflCreate();
        if (ir.ObjectRefl(out, stage, r)) {
            if (ir.ReflEntry(r)) entry = [NSString stringWithUTF8String:ir.ReflEntry(r)];
            // Always capture reflection JSON so cache hits serve any caller needing it.
            const char *text = ir.ReflJSON(r);
            if (text) {
                reflected = [NSString stringWithUTF8String:text];
                ir.ReflReleaseString(text);
            }
        }
        ir.ReflDestroy(r);
        ir.LibDestroy(lib);
        ir.ObjectDestroy(out);
        ir.ObjectDestroy(in);
        ir.CompilerDestroy(compiler);
        if (!bytes) {
            snprintf(err, errlen, "no metallib for stage %d", stage);
            return nil;
        }
        NSError *lib_err = nil;
        dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:data error:&lib_err];
        if (!library) {
            snprintf(err, errlen, "newLibraryWithData: %s", lib_err.localizedDescription.UTF8String ?: "?");
            return nil;
        }
        os_unfair_lock_lock(&ir_cache_lock);
        if (ir_cache_dir && ir_cache.count >= 512) [ir_cache removeAllObjects];
        ir_cache[key] = @[library, entry, reflected ?: @""];
        os_unfair_lock_unlock(&ir_cache_lock);
        if (file_path) {
            NSData *e_data = [entry dataUsingEncoding:NSUTF8StringEncoding];
            NSData *j_data = reflected ? [reflected dataUsingEncoding:NSUTF8StringEncoding] : [NSData data];
            uint32_t h[4] = {IR_MAGIC, (uint32_t)e_data.length, (uint32_t)j_data.length, (uint32_t)bytes.length};
            NSMutableData *out_blob = [NSMutableData dataWithCapacity:16 + e_data.length + j_data.length + bytes.length];
            [out_blob appendBytes:h length:16];
            [out_blob appendData:e_data];
            [out_blob appendData:j_data];
            [out_blob appendData:bytes];
            NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d.%llu", file_path, (int)getpid(), (u64)(uintptr_t)pthread_self()];
            if ([out_blob writeToFile:tmp atomically:NO]) {
                rename(tmp.UTF8String, file_path.UTF8String);
            } else {
                unlink(tmp.UTF8String);
            }
        }
    }

    if (json) *json = reflected;
    NSError *error = nil;
    if (mode == PLAIN) {
        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (!function) snprintf(err, errlen, "no function: %s", error.localizedDescription.UTF8String ?: "");
        return function;
    }
    if (mode == EMULATED_VERTEX) {
        *vertex_output = number(reflected, "vertex_output_size_in_bytes", 0);
        entry = [entry stringByAppendingString:@".dxil_irconverter_object_shader"];
    }
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    bool tessellation = false;
    int size = (int)*vertex_output;
    [constants setConstantValue:&tessellation type:MTLDataTypeBool withName:@"tessellationEnabled"];
    [constants setConstantValue:&size type:MTLDataTypeInt withName:@"vertex_shader_output_size_fc"];
    id<MTLFunction> function = [library newFunctionWithName:entry constantValues:constants error:&error];
    if (!function) snprintf(err, errlen, "no %s: %s", entry.UTF8String, error.localizedDescription.UTF8String ?: "");
    return function;
}

static id<MTLFunction> convert(u64 dxil, u64 len, char *err, size_t errlen, NSString **json)
{
    return convert_as(dxil, len, PLAIN, NULL, 0, err, errlen, json);
}

// "name":[x,y,z] in a reflection's text, into `out`.
static void three(NSString *json, const char *name, u64 *out)
{
    const char *text = json.UTF8String;
    char key[64];
    snprintf(key, sizeof(key), "\"%s\":[", name);
    const char *at = text ? strstr(text, key) : NULL;
    unsigned x = 0, y = 0, z = 0;
    if (at && sscanf(at + strlen(key), "%u,%u,%u", &x, &y, &z) == 3) {
        out[0] = x;
        out[1] = y;
        out[2] = z;
    }
}

// Runs `body` on a thread with a 16 MiB stack (the converter recurses
// deeply; the unix-call stack is 1 MiB).
static void *run_block(void *p)
{
    void (^body)(void) = (__bridge void (^)(void))p;
    body();
    return NULL;
}
static void on_big_stack(void (^body)(void))
{
    pthread_attr_t attr;
    pthread_t thread;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    if (pthread_create(&thread, &attr, run_block, (__bridge void *)body) == 0) pthread_join(thread, NULL);
    pthread_attr_destroy(&attr);
}

// 6: a compute pipeline from a DXIL container that carries its root
// signature; `threads` is its thread-group size.
struct pipeline_args { u64 kind, dxil, len, ok, handle, threads_x, threads_y, threads_z, convert_us, build_us; char err[256]; };
static int use_binary_archive(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && read_archives.count > 0;
}

// From macbox-gdk 67beea2fd, with the "unlowered function call" kind added: Metal's compiler
// service can fail a pipeline for a reason of its own (an XPC interruption, a restart; on
// 2 December one run here had 1,955 render pipelines refused with "Encountered unlowered
// function call to air.read_.v4f32" and a black picture for its whole length, which no other
// run showed). Such a compile is tried again, three times at most, before it counts as refused.
static int is_transient_compiler_error(NSError *error)
{
    NSString *desc = error ? error.localizedDescription : nil;
    if (!desc) return 0;
    return [desc rangeOfString:@"interrupt" options:NSCaseInsensitiveSearch].location != NSNotFound
        || [desc rangeOfString:@"compiler service" options:NSCaseInsensitiveSearch].location != NSNotFound
        || [desc rangeOfString:@"XPC" options:NSCaseInsensitiveSearch].location != NSNotFound
        || [desc rangeOfString:@"unlowered function call" options:NSCaseInsensitiveSearch].location != NSNotFound;
}
#define RETRY_COMPILE(what, make) \
    for (int retry = 0; !pipeline && retry < 3 && is_transient_compiler_error(error); retry++) { \
        static _Atomic u64 said; \
        if (atomic_fetch_add(&said, 1) < 16) \
            fprintf(stderr, "gdkrt_metal: Metal's compiler failed a " what " pipeline (%s): try %d of 3 more\n", \
                    error.localizedDescription.UTF8String ?: "?", retry + 1); \
        usleep(retry == 0 ? 50000 : retry == 1 ? 200000 : 500000); \
        error = nil; \
        pipeline = make; \
    }

static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    if (a->kind != 0) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", a->kind);
        return 0;
    }
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        id<MTLFunction> function = convert(a->dxil, a->len, a->err, sizeof(a->err), &json);
        a->convert_us = (now_ns() - t) / 1000;
        if (!function) return 0;
        three(json, "tg_size", &a->threads_x);
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = function;
        if (use_binary_archive()) {
            cd.binaryArchives = read_archives;
            pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
        }
        if (pipeline) {
            atomic_fetch_add(&archive_hits, 1);
        } else {
            if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
            cd.binaryArchives = nil;
            pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&error];
            RETRY_COMPILE("compute", [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&error])
            if (pipeline) {
                enqueue_archive_add(^(id<MTLBinaryArchive> wa) {
                    [wa addComputePipelineFunctionsWithDescriptor:cd error:nil];
                });
            }
        }
        a->build_us = (now_ns() - t) / 1000;
        if (!pipeline) {
            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
            return 0;
        }
        a->handle = hand_out(pipeline);
        a->ok = 1;
    }
    return 0;
}

// 12: a render pipeline: kind 1, a vertex and a fragment program; kind 2, a
// mesh and a fragment program (no object stage); kind 3, a vertex, a
// geometry and a fragment program, through the converter's geometry
// emulation (the vertex program as an object function, the geometry
// program as a mesh function). `fragment` may be 0 (depth only). Formats are MTLPixelFormat values; each `blend` word packs
// one target's state: enabled (bit 0), source and destination factors and
// operation for colour (bits 1-5, 6-10, 11-13) and alpha (14-18, 19-23,
// 24-26), and the MTLColorWriteMask (27-30). `topology` is the input
// MTLPrimitiveTopologyClass of a vertex pipeline. `threads` returns a mesh
// program's thread-group size; for kind 3, the vertices an object thread
// group runs (whole triangles whose outputs fit the payload), the input
// triangles a mesh thread group takes and the geometry program's instances.
// A vertex input of an input layout: the converter's name for it (the
// semantic in lower case and its index), MTLVertexFormat, byte offset, the
// title's vertex buffer slot, per instance, instance step rate.
struct vertex_input { char name[40]; u64 format, offset, slot, instanced, step_rate; };
struct graphics_args {
    u64 kind, first, first_len, geometry, geometry_len, fragment, fragment_len;
    u64 colors[8], depth, stencil, samples, alpha_to_coverage, topology, blend[8];
    u64 inputs;
    struct vertex_input input[16];
    u64 ok, handle, threads[3], convert_us, build_us;
    char err[256];
};
static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        long vertex_output = 0;
        id<MTLFunction> first = a->kind == 3
            ? convert_as(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, a->err, sizeof(a->err), NULL)
            : convert(a->first, a->first_len, a->err, sizeof(a->err), &json);
        id<MTLFunction> geometry = first && a->kind == 3
            ? convert_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, a->err, sizeof(a->err), &json)
            : nil;
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        id<MTLFunction> fragment = first && (a->kind != 3 || geometry) && a->fragment
            ? convert_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, a->err, sizeof(a->err), NULL) : nil;
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (a->kind == 3 && !geometry) || (a->fragment && !fragment)) return 0;
            t = now_ns();
            NSError *error = nil;
            id<MTLRenderPipelineState> pipeline = nil;
            void (^targets)(MTLRenderPipelineColorAttachmentDescriptorArray *) = ^(MTLRenderPipelineColorAttachmentDescriptorArray *colors) {
                for (int i = 0; i < 8; i++) {
                    if (!a->colors[i]) continue;
                    MTLRenderPipelineColorAttachmentDescriptor *c = colors[i];
                    u64 b = a->blend[i];
                    c.pixelFormat = (MTLPixelFormat)a->colors[i];
                    c.blendingEnabled = b & 1;
                    c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
                    c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
                    c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
                    c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
                    c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
                    c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
                    c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
                }
            };
            if (a->kind == 1) {
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                // An input layout: Metal's vertex fetch, the converter's
                // stage-in attributes from 11, the title's slot s at buffer
                // 6 + s, strides given with each draw's buffers.
                if (a->inputs) {
                    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
                    for (u64 i = 0; i < a->inputs && i < 16; i++) {
                        const struct vertex_input *e = &a->input[i];
                        char name[41];
                        memcpy(name, e->name, 40);
                        name[40] = 0;
                        long index = vertex_input_index(json, name);
                        if (index < 0) continue;
                        MTLVertexAttributeDescriptor *at = v.attributes[11 + index];
                        at.format = (MTLVertexFormat)e->format;
                        at.offset = e->offset;
                        at.bufferIndex = 6 + e->slot;
                        MTLVertexBufferLayoutDescriptor *l = v.layouts[6 + e->slot];
                        l.stride = MTLBufferLayoutStrideDynamic;
                        if (!e->instanced) {
                            l.stepFunction = MTLVertexStepFunctionPerVertex;
                        } else if (e->step_rate) {
                            l.stepFunction = MTLVertexStepFunctionPerInstance;
                            l.stepRate = e->step_rate;
                        } else {
                            l.stepFunction = MTLVertexStepFunctionConstant;
                            l.stepRate = 0;
                        }
                    }
                    d.vertexDescriptor = v;
                }
                if (use_binary_archive()) {
                    d.binaryArchives = read_archives;
                    pipeline = [device newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error];
                    RETRY_COMPILE("render", [device newRenderPipelineStateWithDescriptor:d error:&error])
                    if (pipeline) {
                        enqueue_archive_add(^(id<MTLBinaryArchive> wa) {
                            [wa addRenderPipelineFunctionsWithDescriptor:d error:nil];
                        });
                    }
                }
            } else if (a->kind == 2) {
                three(json, "num_threads", a->threads);
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.meshFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                u64 threads = a->threads[0] * (a->threads[1] ? a->threads[1] : 1) * (a->threads[2] ? a->threads[2] : 1);
                if (threads) d.maxTotalThreadsPerMeshThreadgroup = threads;
                if (use_binary_archive()) {
                    d.binaryArchives = read_archives;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                    RETRY_COMPILE("mesh", [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error])
                    if (pipeline) {
                        enqueue_archive_add(^(id<MTLBinaryArchive> wa) {
                            [wa addMeshRenderPipelineFunctionsWithDescriptor:d error:nil];
                        });
                    }
                }
            } else if (a->kind == 3) {
                long payload = number(json, "max_payload_size_in_bytes", 0);
                long prims = number(json, "max_input_primitives_per_mesh_threadgroup", 0);
                if (vertex_output <= 0 || payload <= 0 || prims <= 0) {
                    SAY(a->err, "geometry emulation sizes: vertex output %ld, payload %ld, primitives %ld", vertex_output, payload, prims);
                    return 0;
                }
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.objectFunction = first;
                d.meshFunction = geometry;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                if (use_binary_archive()) {
                    d.binaryArchives = read_archives;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                    RETRY_COMPILE("mesh", [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error])
                    if (pipeline) {
                        enqueue_archive_add(^(id<MTLBinaryArchive> wa) {
                            [wa addMeshRenderPipelineFunctionsWithDescriptor:d error:nil];
                        });
                    }
                }
                // Whole triangles: as many as the payload holds and an
                // object thread group runs.
                long most = pipeline ? (long)pipeline.maxTotalThreadsPerObjectThreadgroup : 0;
                long vertices = payload / vertex_output / 3 * 3;
                if (vertices > most / 3 * 3) vertices = most / 3 * 3;
                if (pipeline && vertices < 3) {
                    SAY(a->err, "geometry emulation: a %ld-byte vertex leaves no triangle in %ld payload bytes", vertex_output, payload);
                    return 0;
                }
                a->threads[0] = (u64)vertices;
                a->threads[1] = (u64)prims;
                a->threads[2] = (u64)number(json, "instance_count", 1);
            } else {
                SAY(a->err, "graphics kind %llu unknown", a->kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            a->handle = hand_out(pipeline);
            a->ok = 1;
        }
    return 0;
}

// 13: a depth-stencil state. Compares are MTLCompareFunction values, the
// stencil operations MTLStencilOperation values (front, then back face:
// fail, depth fail, pass, compare).
struct depth_args { u64 compare, write, stencil, front[4], back[4], read_mask, write_mask, ok, handle; };
static NTSTATUS make_depth(void *p)
{
    struct depth_args *a = p;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = (MTLCompareFunction)a->compare;
        d.depthWriteEnabled = a->write != 0;
        if (a->stencil) {
            MTLStencilDescriptor *faces[2] = {[MTLStencilDescriptor new], [MTLStencilDescriptor new]};
            const u64 *ops[2] = {a->front, a->back};
            for (int f = 0; f < 2; f++) {
                faces[f].stencilFailureOperation = (MTLStencilOperation)ops[f][0];
                faces[f].depthFailureOperation = (MTLStencilOperation)ops[f][1];
                faces[f].depthStencilPassOperation = (MTLStencilOperation)ops[f][2];
                faces[f].stencilCompareFunction = (MTLCompareFunction)ops[f][3];
                faces[f].readMask = (uint32_t)a->read_mask;
                faces[f].writeMask = (uint32_t)a->write_mask;
            }
            d.frontFaceStencil = faces[0];
            d.backFaceStencil = faces[1];
        }
        id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:d];
        if (!state) return 0;
        a->handle = hand_out(state);
        a->ok = 1;
    }
    return 0;
}

// The command stream: 64-bit words, each command a header word (kind in
// bits 0-15, its length in words, header included, in bits 16-31) and its
// operands. Kinds (crates/gdkrt-gpu/src/metal/stream.rs keeps the same):
enum {
    K_DISPATCH = 1,  // pipeline, resource heap, sampler heap, tlab address, tlab bytes, groups x y z, threads x y z
    K_BARRIER = 2,   // (nothing): earlier writes are visible to later commands
    K_COPY = 3,      // source buffer, source offset, destination buffer, destination offset, bytes
    K_FILL = 4,      // buffer, offset, bytes, byte value
    K_PASS = 5,      // a render pass: 8 colours (texture, level | slice << 16, load | store << 8,
                     // clear red | green << 32, clear blue | alpha << 32, as float bits), depth
                     // (texture, level | slice << 16, load | store << 8, clear depth bits), stencil
                     // (texture, level | slice << 16, load | store << 8, clear value), width,
                     // height, samples, layers. Load: 0 load, 1 clear, 2 don't care. Store: 0
                     // store, 1 don't care.
    K_END_PASS = 6,  // (nothing)
    K_RENDER_PIPELINE = 7, // pipeline, depth-stencil state (0: none)
    K_RASTER = 8,    // cull, winding, fill, depth bias, slope, clamp (float bits), depth clip mode
    K_VIEWPORTS = 9, // count, then x | y << 32, width | height << 32, near | far << 32 (float bits) each
    K_SCISSORS = 10, // count, then x | y << 32, width | height << 32 each
    K_BLEND_COLOR = 11, // red | green << 32, blue | alpha << 32 (float bits)
    K_STENCIL_REF = 12, // front, back
    K_ARGS = 13,     // stage (0 vertex, 1 fragment, 2 mesh, 3 object), tlab address, tlab bytes, resource heap, sampler heap
    K_DRAW = 14,     // primitive, vertex start, vertex count, instances, base instance
    K_DRAW_INDEXED = 15, // primitive, index count, index type (0 16-bit, 1 32-bit), index buffer,
                     // index offset, instances, base vertex, base instance
    K_DRAW_MESH = 16, // groups x y z, threads per mesh group x y z
    K_UPLOAD = 17,   // buffer, offset, row bytes, image bytes, texture, level, slice, x, y, z, width, height, depth
    K_DOWNLOAD = 18, // texture, level, slice, x, y, z, width, height, depth, buffer, offset, row bytes, image bytes
    K_DRAW_GEOMETRY = 19, // through a kind 3 pipeline: index type (0 none, 1 16-bit, 2 32-bit), index
                     // buffer GPU address, count, instances, first vertex or index, base vertex,
                     // base instance, vertices per object group, triangles per mesh group, instances
                     // of the geometry program
    K_COPY_TEXTURE = 20, // source texture, slice, level, x, y, z, width, height, depth, destination
                     // texture, slice, level, x, y, z
    K_VERTEX_BUFFERS = 22, // count, then per buffer: the title's slot, buffer, offset, stride
    K_INDIRECT = 21, // ExecuteIndirect of one argument: kind (0 draw, 1 indexed draw, 2 dispatch, 3 mesh
                     // dispatch), records buffer, offset, stride, most records, count buffer (0: none),
                     // offset, the most groups in x (its upper half: the clamp's flags, 1 unfilled records
                     // run empty); then a draw's primitive, an indexed draw's primitive,
                     // index type (0 16-bit, 1 32-bit), index buffer and offset, a dispatch's pipeline,
                     // resource heap, sampler heap, tlab address, tlab bytes, threads x y z, a mesh
                     // dispatch's threads x y z (16 operands in all)
    K_SYNC_DEPTH = 23, // mode (0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8), src tex, dst tex, w, h
    K_AMBIENT = 24, // pass (0 keep..6 hold), uav tex, srv tex, sky tex, gx, gy, gz, const_ptr, const_len
    K_CLEAR_UAV = 25, // mode (0 buf, 1..9 tex), handle, p2, p3, p4, v0|v1, v2|v3
    K_EXPAND_RECTS_INDIRECT = 26, // slot, src_buf, src_off, stride, max_rects, elems_len, elems...
};

// Indirect records are clamped on the GPU before they run, as the D3D12
// path clamps them (src/indirect-clamp.hlsl, the same rules): vertex and
// index counts to 2^24, instances to 2^26 vertex instances, groups to
// 65,535 a dimension (x up to `widest`) and 2^20 a dispatch, mesh
// dispatches one-dimensional, and a budget of 2^27 vertex instances or
// threads per command buffer past which records run empty. Records past
// the count run empty too. The clamped records go to the command buffer's
// scratch, 20 bytes each (a budget word first); indirect draws are clamped
// before their render pass, so that nothing comes between its draws.
// With flag 1 (INDIRECT_UNFILLED=1, crates/gdkrt-gpu/src/
// indirect_unfilled.rs; from 64bitMango 2ddf33f3) a record the title has not
// filled, where it leaves all ones, runs empty and is charged nothing: a
// draw of 2^23 vertices or indices an instance or more, a mesh dispatch of
// more than 65,535 groups. Dispatches are clamped as without it. With the flags' bit 2
// (MESH_FIRST_COUNT, indirect_unfilled.rs; from pragyaangaur 118f5594) a mesh record
// runs its first count alone, as (x, 1, 1): the console's mesh dispatches are
// one-dimensional, and the terrain's tessellation stores (n, 0, 0).
static const char *CLAMP_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "static uint clamped(device const uint *a, device uint *d, uint kind, uint widest, uint vertices, uint flags) {\n"
    "    if (kind <= 1 || kind >= 4) {\n"
    "        uint indexed = (kind == 1 || kind == 5) ? 1u : 0u;\n"
    "        uint count = min(a[0], 1u << 24);\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        if ((flags & 1u) != 0 && a[0] >= (1u << 23)) { count = 0; instances = 0; }\n"
    "        d[0] = count; d[1] = instances; d[2] = a[2]; d[3] = a[3]; d[4] = indexed ? a[4] : 0;\n"
    "        if (kind >= 4) {\n"
    "            uint gx = (count && instances && vertices) ? (count + vertices - 1u) / vertices : 0u;\n"
    "            d[5] = gx; d[6] = gx ? instances : 0u; d[7] = gx ? 1u : 0u;\n"
    "        }\n"
    "        return count * instances;\n"
    "    }\n"
    "    uint3 g = uint3(a[0], a[1], a[2]);\n"
    "    if (kind == 2) {\n"
    "        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));\n"
    "        if ((g.y != 0 && g.x > (1u << 20) / g.y) || (g.z != 0 && g.x * g.y > (1u << 20) / g.z)) g = uint3(0);\n"
    "    } else {\n"
    "        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));\n"
    "        if ((flags & 2u) != 0) { uint one = g.x > 0u ? 1u : 0u; g = uint3(g.x, one, one); }\n"
    "        if ((flags & 1u) != 0 && a[0] > 65535u) g = uint3(0);\n"
    "    }\n"
    "    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = 0; d[4] = 0;\n"
    "    return g.x * g.y * g.z * (kind == 2 ? 64u : 128u);\n"
    "}\n"
    "struct ClampJob {\n"
    "    ulong in_gpu;\n"
    "    ulong count_gpu;\n"
    "    uint out_off, kind, stride, records, counted, widest, vertices, flags;\n"
    "};\n"
    "kernel void clamp_batch(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest_base [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_threadgroup]]) {\n"
    "    ClampJob r = jobs[tg];\n"
    "    device const uchar *args = (device const uchar *)r.in_gpu;\n"
    "    device const uint *count = (device const uint *)r.count_gpu;\n"
    "    device uint *dest = (device uint *)(dest_base + r.out_off);\n"
    "    threadgroup uint costs[64];\n"
    "    uint walked = r.counted ? min(r.records, count[0]) : r.records;\n"
    "    uint words = r.kind >= 4 ? 8u : 5u;\n"
    "    for (uint tile = 0; tile < (r.records + 63) / 64; tile++) {\n"
    "        uint record = tile * 64 + lane;\n"
    "        device uint *d = dest + record * words;\n"
    "        uint cost = 0;\n"
    "        if (record < walked) cost = clamped((device const uint *)(args + record * r.stride), d, r.kind, r.widest, r.vertices, r.flags);\n"
    "        else if (record < r.records) {\n"
    "            for (uint j = 0; j < words; j++) d[j] = 0;\n"
    "        }\n"
    "        costs[lane] = cost;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lane == 0 && tile * 64 < walked) {\n"
    "            uint used = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "            uint left = (1u << 27) - min(used, 1u << 27);\n"
    "            uint spent = 0;\n"
    "            for (uint i = 0; i < 64; i++) {\n"
    "                if (costs[i] > left) { costs[i] = 0xffffffffu; left = 0; } else { left -= costs[i]; spent += costs[i]; }\n"
    "            }\n"
    "            if (spent) atomic_fetch_add_explicit(budget, spent, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (costs[lane] == 0xffffffffu) {\n"
    "            d[0] = 0;\n"
    "            if (r.kind >= 4) { d[5] = 0; d[6] = 0; d[7] = 0; }\n"
    "        }\n"
    "    }\n"
    "}\n";

// Compute kernels that sync a depth/stencil texture with its compute-writable twin
// (matching crates/gdkrt-gpu/src/twin.rs, including the 16-bit 0x37800080 scale).
// Apple Silicon forbids compute `access::write` on depth/stencil pixel formats, so
// twin -> depth/stencil copies go through a scratch buffer + MTLBlitCommandEncoder
// (with `u16_to_f32_buf` converting R16_UINT -> float32 for upgraded D16 -> Depth32Float).
static const char *SYNC_DEPTH_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void u16_to_f32_buf(texture2d<uint, access::read> s [[texture(0)]], device float *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = float(s.read(p).x) * as_type<float>(0x37800080u);\n"
    "}\n"
    "kernel void depth_to_u16(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(uint(saturate(s.read(p).x) * 65535.0f + 0.5f), 0, 0, 0), p);\n"
    "}\n"
    "kernel void depth_to_u32(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(as_type<uint>(s.read(p).x), 0, 0, 0), p);\n"
    "}\n"
    "kernel void u8_copy(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(s.read(p).x, 0, 0, 0), p);\n"
    "}\n";

static id<MTLComputePipelineState> sync_depth_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[4];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SYNC_DEPTH_SOURCE] options:nil error:&e];
        static NSString *names[4] = {@"u16_to_f32_buf", @"depth_to_u16", @"depth_to_u32", @"u8_copy"};
        for (int i = 0; i < 4; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "gdkrt_metal: sync_depth[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 4 ? made[mode] : nil;
}

// Serial-ring pool of private scratch MTLBuffers (never overwritten while in-flight on GPU).
static id<MTLBuffer> acquire_private_scratch(
    __strong id<MTLBuffer> *ring, u64 *serials, int cap_slots,
    u64 bytes, u64 done_serial, int *out_slot)
{
    *out_slot = -1;
    for (int i = 0; i < cap_slots; i++) {
        if (ring[i] && serials[i] <= done_serial && ring[i].length >= bytes) {
            *out_slot = i;
            return ring[i];
        }
    }
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want
                                             options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    for (int i = 0; i < cap_slots; i++) {
        if (!ring[i] || serials[i] <= done_serial) {
            ring[i] = next;
            *out_slot = i;
            break;
        }
    }
    return next;
}

// Compute kernels for ClearUnorderedAccessViewUint / Float (buffers & 2D/2DArray/3D textures).
static const char *CLEAR_UAV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearUavArgs { uint4 v; uint x0; uint y0; uint w; uint h; uint slices; uint channels; uint z0; uint _pad; };\n"
    "kernel void clear_buf_u32(device uint *dst [[buffer(0)]], constant ClearUavArgs &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.w) { uint ch = max(a.channels, 1u); dst[id] = a.v[id % ch]; }\n"
    "}\n"
    "kernel void clear_tex2d_f(texture2d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_u(texture2d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_i(texture2d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2da_f(texture2d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_u(texture2d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_i(texture2d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex3d_f(texture3d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_u(texture3d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_i(texture3d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void scale_tex3d_f(texture3d<float, access::read_write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) { uint3 c = uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z); d.write(d.read(c) * as_type<float>(a.v.x), c); }\n"
    "}\n";

struct clear_uav_args { uint32_t v[4]; uint32_t x0, y0, w, h, slices, channels, z0, _pad; };

static id<MTLComputePipelineState> clear_uav_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[11];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_UAV_SOURCE] options:nil error:&e];
        static NSString *names[11] = {
            @"clear_buf_u32",
            @"clear_tex2d_f", @"clear_tex2d_u", @"clear_tex2d_i",
            @"clear_tex2da_f", @"clear_tex2da_u", @"clear_tex2da_i",
            @"clear_tex3d_f", @"clear_tex3d_u", @"clear_tex3d_i",
            @"scale_tex3d_f"
        };
        for (int i = 0; i < 11; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "gdkrt_metal: clear_uav[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 11 ? made[mode] : nil;
}

// Compute kernels for GPU-side indirect RECTANGLE_LIST vertex expansion (3 corners -> 6 triangle vertices).
static const char *EXPAND_RECTS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RectExpandParams {\n"
    "    uint stride; uint max_rects; uint elems_len; uint indexed; uint src_verts;\n"
    "    uint elem_off[16]; uint elem_kind[16]; uint elem_n[16];\n"
    "};\n"
    "struct RectRewriteParams { uint max_rects; uint is_indexed; };\n"
    "static inline uint elem_bytes(uint k) { return k == 0 ? 4u : ((k == 1 || k == 2 || k == 4) ? 2u : 1u); }\n"
    "static inline float read_comp(const device uchar *p, uint k) {\n"
    "    if (k == 0) { uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); return as_type<float>(u); }\n"
    "    if (k == 1) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(as_type<half>(u)); }\n"
    "    if (k == 2) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(u) / 65535.0f; }\n"
    "    if (k == 3) { return float(p[0]) / 255.0f; }\n"
    "    if (k == 4) { short s = as_type<short>(ushort(uint(p[0]) | (uint(p[1]) << 8))); return max(float(s) / 32767.0f, -1.0f); }\n"
    "    char s = as_type<char>(p[0]); return max(float(s) / 127.0f, -1.0f);\n"
    "}\n"
    "static inline void write_comp(device uchar *p, uint k, float v) {\n"
    "    if (k == 0) { uint u = as_type<uint>(v); p[0]=u&255; p[1]=(u>>8)&255; p[2]=(u>>16)&255; p[3]=(u>>24)&255; }\n"
    "    else if (k == 1) { ushort u = as_type<ushort>(half(v)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 2) { ushort u = ushort(rint(clamp(v, 0.0f, 1.0f) * 65535.0f)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 3) { p[0] = uchar(rint(clamp(v, 0.0f, 1.0f) * 255.0f)); }\n"
    "    else if (k == 4) { ushort u = as_type<ushort>(short(rint(clamp(v, -1.0f, 1.0f) * 32767.0f))); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else { p[0] = as_type<uchar>(char(rint(clamp(v, -1.0f, 1.0f) * 127.0f))); }\n"
    "}\n"
    "static inline uint fetch_index(const device uchar *ib, uint idx, uint indexed, int base_v, uint max_v) {\n"
    "    uint raw = (indexed == 2u)\n"
    "        ? (uint(ib[idx*4u]) | (uint(ib[idx*4u+1u]) << 8) | (uint(ib[idx*4u+2u]) << 16) | (uint(ib[idx*4u+3u]) << 24))\n"
    "        : (uint(ib[idx*2u]) | (uint(ib[idx*2u+1u]) << 8));\n"
    "    int v = int(raw) + base_v;\n"
    "    return uint(clamp(v, 0, max(int(max_v) - 1, 0)));\n"
    "}\n"
    "kernel void expand_rects_indirect(\n"
    "    const device uint *args [[buffer(0)]],\n"
    "    const device uchar *src [[buffer(1)]],\n"
    "    device uchar *dst [[buffer(2)]],\n"
    "    constant RectExpandParams &p [[buffer(3)]],\n"
    "    const device uchar *ib [[buffer(4)]],\n"
    "    uint rid [[thread_position_in_grid]]\n"
    ") {\n"
    "    uint rects = min(args[0] / 3u, p.max_rects);\n"
    "    if (rid >= rects || p.stride == 0 || p.src_verts == 0) return;\n"
    "    uint start_i = args[2];\n"
    "    uint v0, v1, v2;\n"
    "    if (p.indexed == 0u) {\n"
    "        uint last = p.src_verts - 1u;\n"
    "        v0 = min(start_i + rid * 3u, last);\n"
    "        v1 = min(v0 + 1u, last);\n"
    "        v2 = min(v0 + 2u, last);\n"
    "    } else {\n"
    "        int bv = as_type<int>(args[3]);\n"
    "        v0 = fetch_index(ib, start_i + rid * 3u, p.indexed, bv, p.src_verts);\n"
    "        v1 = fetch_index(ib, start_i + rid * 3u + 1u, p.indexed, bv, p.src_verts);\n"
    "        v2 = fetch_index(ib, start_i + rid * 3u + 2u, p.indexed, bv, p.src_verts);\n"
    "    }\n"
    "    uint s0 = v0 * p.stride;\n"
    "    uint s1 = v1 * p.stride;\n"
    "    uint s2 = v2 * p.stride;\n"
    "    uint right = 1u;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        if (k <= 1u && n >= 2u && off + 2u * eb <= p.stride) {\n"
    "            float2 q0 = float2(read_comp(src + s0 + off, k), read_comp(src + s0 + off + eb, k));\n"
    "            float2 q1 = float2(read_comp(src + s1 + off, k), read_comp(src + s1 + off + eb, k));\n"
    "            float2 q2 = float2(read_comp(src + s2 + off, k), read_comp(src + s2 + off + eb, k));\n"
    "            float d0 = abs(dot(q1 - q0, q2 - q0));\n"
    "            float d1 = abs(dot(q0 - q1, q2 - q1));\n"
    "            float d2 = abs(dot(q0 - q2, q1 - q2));\n"
    "            right = (d0 <= d1 && d0 <= d2) ? 0u : ((d1 <= d2) ? 1u : 2u);\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint a = (right + 2u) % 3u, b = (right + 1u) % 3u;\n"
    "    uint sv[3] = { s0, s1, s2 };\n"
    "    uint map[6] = { 0u, 1u, 2u, a, b, a };\n"
    "    uint db = rid * 6u * p.stride;\n"
    "    for (uint slot = 0; slot < 6u; slot++) {\n"
    "        uint sp = sv[map[slot]], dp = db + slot * p.stride;\n"
    "        for (uint i = 0; i < p.stride; i++) dst[dp + i] = src[sp + i];\n"
    "    }\n"
    "    uint d5 = db + 5u * p.stride;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;\n"
    "        uint cnt = min(n, inside);\n"
    "        for (uint c = 0; c < cnt; c++) {\n"
    "            uint co = off + c * eb;\n"
    "            float va = read_comp(src + sv[a] + co, k);\n"
    "            float vb = read_comp(src + sv[b] + co, k);\n"
    "            float vr = read_comp(src + sv[right] + co, k);\n"
    "            write_comp(dst + d5 + co, k, va + vb - vr);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void rewrite_rect_indirect(device uint *args [[buffer(0)]], constant RectRewriteParams &rw [[buffer(1)]]) {\n"
    "    uint rects = min(args[0] / 3u, rw.max_rects);\n"
    "    args[0] = rects * 6u;\n"
    "    args[2] = 0u;\n"
    "    if (rw.is_indexed != 0u) args[3] = args[4];\n"
    "}\n";

struct rect_expand_params {
    uint32_t stride, max_rects, elems_len, indexed, src_verts;
    uint32_t elem_off[16], elem_kind[16], elem_n[16];
};
struct rect_rewrite_params { uint32_t max_rects, is_indexed; };

static id<MTLComputePipelineState> expand_rects_pipeline(int rewrite)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:EXPAND_RECTS_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"expand_rects_indirect", @"rewrite_rect_indirect"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "gdkrt_metal: expand_rects[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[rewrite ? 1 : 0];
}

// Compute kernels for AMBIENT=estimate (exact MSL mirror of ambient_estimate_set.rs::SOURCE).
static const char *AMBIENT_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "constant uint CX = 64u, CY = 36u, CELLS = 2304u, PX = 160u, PY = 90u, FLOOR_AT = 2u * 2304u + 1u;\n"
    "constant float AMBIENT_RAD[12] = {\n"
    "    0.20412415f, 0.35355339f, 0.45643546f, 0.54006172f,\n"
    "    0.61237244f, 0.67700320f, 0.73598007f, 0.79056942f,\n"
    "    0.84162541f, 0.88975652f, 0.93541435f, 0.97894501f\n"
    "};\n"
    "struct AmbientSet {\n"
    "    float level; float strength; float radius; float near_z;\n"
    "    float tan_y; float follow; float most; uint width;\n"
    "    uint height; uint flat; float air; uint slices;\n"
    "    float jump; float fresh; float dt; float held;\n"
    "    float mean_part; float turn; float least_part; float most_part;\n"
    "    float sky_gain; float sky_least; float sky_power; float floor_r;\n"
    "    float floor_g; float floor_b; uint sky_width; uint sky_height;\n"
    "    float reflect_least;\n"
    "};\n"
    "static inline float luma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }\n"
    "static inline float seen_z(texture2d<float, access::read> depth, int2 p, int2 max_p, float near_z) {\n"
    "    int2 c = clamp(p, int2(0, 0), max_p);\n"
    "    return min(near_z / max(depth.read(uint2(c)).x, 1e-7f), 1000.0f);\n"
    "}\n"
    "static inline float3 seen_fast(texture2d<float, access::read> depth, int2 p, int2 max_p,\n"
    "                               float2 half_size, float2 proj_scale, float near_z) {\n"
    "    float z = seen_z(depth, p, max_p, near_z);\n"
    "    return float3((float2(p) - half_size) * proj_scale * z, z);\n"
    "}\n"
    "static inline float3 seen(texture2d<float, access::read> depth, int2 p, float2 size, float near_z, float tan_y) {\n"
    "    int2 c = clamp(p, int2(0, 0), int2(size) - 1);\n"
    "    float d = depth.read(uint2(c)).x;\n"
    "    float z = min(near_z / max(d, 1e-7f), 1000.0f);\n"
    "    float2 ndc = (float2(p) + 0.5f) / size * 2.0f - 1.0f;\n"
    "    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);\n"
    "}\n"
    "static inline float3 unpack9995(uint v) {\n"
    "    return float3(v & 511u, (v >> 9u) & 511u, (v >> 18u) & 511u) * exp2(float(v >> 27u) - 24.0f);\n"
    "}\n"
    "static inline uint pack9995(float3 c) {\n"
    "    c = clamp(c, 0.0f, 65408.0f);\n"
    "    float top = max(c.x, max(c.y, c.z));\n"
    "    int e = clamp(int(floor(log2(max(top, 1e-9f)))) + 16, 0, 31);\n"
    "    float scale = exp2(float(24 - e));\n"
    "    if (top * scale >= 511.5f) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }\n"
    "    uint3 m = min(uint3(c * scale + 0.5f), uint3(511u));\n"
    "    return m.x | (m.y << 9u) | (m.z << 18u) | (uint(e) << 27u);\n"
    "}\n"
    "kernel void ambient_keep(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                         texture2d<float, access::read> radiance [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= CX || at.y >= CY) return;\n"
    "    float3 sum = float3(0.0f);\n"
    "    for (uint y = 0; y < 5; y++)\n"
    "        for (uint x = 0; x < 5; x++) {\n"
    "            uint2 p = uint2((float2(at) + (float2(x, y) + 0.5f) / 5.0f) * float2(s.width, s.height) / float2(CX, CY));\n"
    "            p = min(p, uint2(s.width - 1, s.height - 1));\n"
    "            float3 c = radiance.read(p).xyz;\n"
    "            bool sane = c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f && c.x < 65100.0f && c.y < 65100.0f && c.z < 65100.0f;\n"
    "            if (!sane) c = float3(0.0f);\n"
    "            sum += c / max(1.0f, luma(c) / 20.0f);\n"
    "        }\n"
    "    cells[at.y * CX + at.x] = float4(sum / 25.0f, 1.0f);\n"
    "}\n"
    "kernel void ambient_mean(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                         texture2d<float, access::read> sky [[texture(2)]], uint lid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup float3 partial[256];\n"
    "    float3 local = float3(0.0f);\n"
    "    for (uint i = lid; i < CELLS; i += 256u) local += cells[i].xyz;\n"
    "    partial[lid] = local;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint stride = 128u; stride > 0u; stride >>= 1u) {\n"
    "        if (lid < stride) partial[lid] += partial[lid + stride];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup float3 sky_partial[64];\n"
    "    bool do_sky = (s.sky_gain > 0.0f && s.sky_width > 0 && s.sky_height > 0);\n"
    "    if (do_sky && lid < 64u) {\n"
    "        const uint N = 8u;\n"
    "        uint x = lid & 7u, y = lid >> 3u;\n"
    "        uint2 sp = uint2((x * 2u + 1u) * s.sky_width / (N * 2u), (y * 2u + 1u) * s.sky_height / (N * 2u));\n"
    "        sky_partial[lid] = clamp(sky.read(sp).xyz, 0.0f, 8.0f);\n"
    "    }\n"
    "    if (do_sky) {\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint stride = 32u; stride > 0u; stride >>= 1u) {\n"
    "            if (lid < stride) sky_partial[lid] += sky_partial[lid + stride];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    if (lid != 0u) return;\n"
    "    float4 was = cells[CELLS];\n"
    "    float3 mean = partial[0] / float(CELLS);\n"
    "    float a = max(luma(mean), 1e-5f), b = max(luma(was.xyz), 1e-5f);\n"
    "    bool jumped = s.jump > 0.0f && max(a / b, b / a) > s.jump;\n"
    "    float age = 0.001f;\n"
    "    if (was.w > 0.0f && !jumped) { age = was.w + s.dt; mean = mix(was.xyz, mean, s.follow); }\n"
    "    cells[CELLS] = float4(mean, age);\n"
    "    float3 least_light = float3(s.floor_r, s.floor_g, s.floor_b);\n"
    "    if (do_sky) {\n"
    "        float3 dome = sky_partial[0] / 64.0f;\n"
    "        float m = luma(dome);\n"
    "        const float3 NIGHT = float3(0.6f, 0.75f, 1.0f);\n"
    "        float3 hue = mix(NIGHT, mix(float3(1.0f), dome / max(m, 1e-6f), 0.5f), saturate(m / 0.05f));\n"
    "        least_light = hue * (s.sky_gain * pow(max(m, 0.0f), s.sky_power) + s.sky_least);\n"
    "    }\n"
    "    cells[FLOOR_AT] = float4(least_light, 1.0f);\n"
    "}\n"
    "kernel void ambient_place(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                          texture2d<float, access::read> depth [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= CX || at.y >= CY) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    float3 p = seen(depth, int2((float2(at) + 0.5f) * size / float2(CX, CY)), size, s.near_z, s.tan_y);\n"
    "    cells[CELLS + 1u + at.y * CX + at.x] = float4(p, p.z * p.z);\n"
    "}\n"
    "kernel void ambient_gather(device const float4 *cells [[buffer(0)]], device float4 *points [[buffer(1)]],\n"
    "                           constant AmbientSet &s [[buffer(2)]], texture2d<float, access::read> depth [[texture(1)]],\n"
    "                           uint2 at [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {\n"
    "    bool in_bounds = (at.x < PX && at.y < PY);\n"
    "    float3 p = float3(0.0f);\n"
    "    float r2 = 0.25f;\n"
    "    if (in_bounds) {\n"
    "        float2 size = float2(s.width, s.height);\n"
    "        p = seen(depth, int2((float2(at) + 0.5f) * size / float2(PX, PY)), size, s.near_z, s.tan_y);\n"
    "        r2 = 0.25f + 0.0025f * p.z * p.z;\n"
    "    }\n"
    "    float whole = 0.0f;\n"
    "    float3 toward = float3(0.0f), light = float3(0.0f), red = float3(0.0f), green = float3(0.0f), blue = float3(0.0f);\n"
    "    threadgroup float4 tpos[64];\n"
    "    threadgroup float4 tcol[64];\n"
    "    for (uint base = 0u; base < CELLS; base += 64u) {\n"
    "        tpos[lid]       = cells[CELLS + 1u + base + lid];\n"
    "        tcol[lid]       = cells[base + lid];\n"
    "        tpos[lid + 32u] = cells[CELLS + 1u + base + lid + 32u];\n"
    "        tcol[lid + 32u] = cells[base + lid + 32u];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (in_bounds) {\n"
    "            for (uint j = 0u; j < 64u; j++) {\n"
    "                float4 c = tpos[j];\n"
    "                float3 L = tcol[j].xyz;\n"
    "                float3 d = c.xyz - p;\n"
    "                float dd = dot(d, d);\n"
    "                float w = c.w / (dd + r2);\n"
    "                float3 dir = d * rsqrt(dd + 0.25f * r2);\n"
    "                whole += w; toward += w * dir; light += w * L;\n"
    "                red += w * L.x * dir; green += w * L.y * dir; blue += w * L.z * dir;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (!in_bounds) return;\n"
    "    whole = max(whole, 1e-6f); light /= whole; toward /= whole;\n"
    "    uint at0 = (at.y * PX + at.x) * 3u;\n"
    "    points[at0]      = float4(red / whole - light.x * toward, light.x);\n"
    "    points[at0 + 1u] = float4(green / whole - light.y * toward, light.y);\n"
    "    points[at0 + 2u] = float4(blue / whole - light.z * toward, light.z);\n"
    "}\n"
    "kernel void ambient_raise(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                          constant AmbientSet &s [[buffer(2)]], texture2d<uint, access::read_write> light [[texture(0)]],\n"
    "                          texture2d<float, access::read> depth [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    int2 max_p = int2(s.width - 1u, s.height - 1u);\n"
    "    int2 p = int2(at);\n"
    "    float4 around = cells[CELLS];\n"
    "    float3 found = around.xyz * s.level;\n"
    "    float open = 1.0f;\n"
    "    if (s.flat == 0u) {\n"
    "        float2 half_size = 0.5f * size - 0.5f;\n"
    "        float py_scale = 2.0f * s.tan_y / size.y;\n"
    "        float2 proj_scale = float2(py_scale, -py_scale);\n"
    "        float3 c = seen_fast(depth, p, max_p, half_size, proj_scale, s.near_z);\n"
    "        float3 l = seen_fast(depth, p + int2(-1, 0), max_p, half_size, proj_scale, s.near_z);\n"
    "        float3 r = seen_fast(depth, p + int2(1, 0), max_p, half_size, proj_scale, s.near_z);\n"
    "        float3 u = seen_fast(depth, p + int2(0, -1), max_p, half_size, proj_scale, s.near_z);\n"
    "        float3 d = seen_fast(depth, p + int2(0, 1), max_p, half_size, proj_scale, s.near_z);\n"
    "        float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;\n"
    "        float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;\n"
    "        float3 n = normalize(cross(dy, dx) + float3(0.0f, 0.0f, -1e-9f));\n"
    "        if (dot(n, c) > 0.0f) n = -n;\n"
    "        float inv_cz = 1.0f / c.z;\n"
    "        float px = min(s.radius * inv_cz / py_scale, 128.0f);\n"
    "        float noise = fract(52.9829189f * fract(dot(float2(p), float2(0.06711056f, 0.00583715f))));\n"
    "        if (s.strength > 0.0f && px >= 1.5f && c.z < 400.0f) {\n"
    "            const float rot_c = -0.73736888f, rot_s = 0.67549029f;\n"
    "            float ca;\n"
    "            float sa = sincos(noise * 6.2831853f, ca);\n"
    "            float inv_r2 = 1.0f / (s.radius * s.radius);\n"
    "            float bias = 0.004f * c.z + 0.005f;\n"
    "            float shut = 0.0f;\n"
    "            for (int i = 0; i < 12; i++) {\n"
    "                float2 o = float2(ca, sa) * (AMBIENT_RAD[i] * px);\n"
    "                float3 v = seen_fast(depth, p + int2(round(o)), max_p, half_size, proj_scale, s.near_z) - c;\n"
    "                float vv = dot(v, v);\n"
    "                float over = dot(v, n) - bias;\n"
    "                shut += max(over, 0.0f) * rsqrt(vv + 1e-6f) * saturate(1.0f - vv * inv_r2);\n"
    "                float nca = ca * rot_c - sa * rot_s;\n"
    "                sa = ca * rot_s + sa * rot_c;\n"
    "                ca = nca;\n"
    "            }\n"
    "            open = saturate(1.0f - s.strength * (2.0f / 12.0f) * shut);\n"
    "        }\n"
    "        float2 cell_scale = size / float2(PX, PY);\n"
    "        float2 g = (float2(p) + 0.5f) * (float2(PX, PY) / size) - 0.5f + (noise - 0.5f) * 0.5f;\n"
    "        int2 g0 = int2(floor(g));\n"
    "        float2 f = g - float2(g0);\n"
    "        float4 sr = float4(0.0f), sg = float4(0.0f), sb = float4(0.0f);\n"
    "        float sum = 0.0f;\n"
    "        for (int k = 0; k < 4; k++) {\n"
    "            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX - 1, PY - 1));\n"
    "            float z = seen_z(depth, int2((float2(q) + 0.5f) * cell_scale), max_p, s.near_z);\n"
    "            float bx = (k & 1) != 0 ? f.x : 1.0f - f.x;\n"
    "            float by = (k >> 1) != 0 ? f.y : 1.0f - f.y;\n"
    "            float w = (bx * by + 1e-3f) / (0.02f + abs(z - c.z) * inv_cz);\n"
    "            uint at0 = uint(q.y * int(PX) + q.x) * 3u;\n"
    "            sr += w * points[at0]; sg += w * points[at0 + 1u]; sb += w * points[at0 + 2u]; sum += w;\n"
    "        }\n"
    "        float inv_sum = 1.0f / sum;\n"
    "        float3 all = float3(sr.w, sg.w, sb.w) * inv_sum;\n"
    "        float3 lit = all + s.turn * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) * inv_sum;\n"
    "        lit = clamp(lit, s.least_part * all, s.most_part * all);\n"
    "        found = mix(lit, around.xyz, s.mean_part) * s.level * open;\n"
    "    }\n"
    "    found = max(found, cells[FLOOR_AT].xyz * open);\n"
    "    float3 written = found;\n"
    "    if (s.most > 0.0f) {\n"
    "        float3 was = unpack9995(light.read(at).x);\n"
    "        float bound = s.most;\n"
    "        if (s.fresh > 0.0f) bound = mix(1.0f, s.most, saturate(around.w / s.fresh));\n"
    "        float top = max(luma(found) * bound, 1e-6f);\n"
    "        was *= min(1.0f, top / max(luma(was), 1e-6f));\n"
    "        written = max(was, found);\n"
    "    }\n"
    "    light.write(uint4(pack9995(written), 0u, 0u, 0u), at);\n"
    "}\n"
    "kernel void ambient_air(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                        constant AmbientSet &s [[buffer(2)]], texture3d<float, access::read_write> scattered [[texture(0)]],\n"
    "                        uint3 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height || at.z >= s.slices) return;\n"
    "    uint2 q = min(uint2((float2(at.xy) + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));\n"
    "    uint at0 = (q.y * PX + q.x) * 3u;\n"
    "    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);\n"
    "    float away = float(at.z) / float(s.slices);\n"
    "    float cap = s.air * max(mix(luma(cells[CELLS].xyz), luma(seen_there), away), luma(cells[FLOOR_AT].xyz));\n"
    "    float4 c = scattered.read(at);\n"
    "    float has = luma(c.xyz);\n"
    "    if (has > cap) scattered.write(float4(c.xyz * (cap / has), c.w), at);\n"
    "}\n"
    "kernel void ambient_hold(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                         constant AmbientSet &s [[buffer(2)]], texture2d<uint, access::read_write> light [[texture(0)]],\n"
    "                         uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height) return;\n"
    "    uint2 q = min(uint2((float2(at) + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));\n"
    "    uint at0 = (q.y * PX + q.x) * 3u;\n"
    "    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);\n"
    "    float cap = max(luma(mix(seen_there, cells[CELLS].xyz, s.mean_part)) * s.level, luma(cells[FLOOR_AT].xyz)) * s.held;\n"
    "    float3 there = unpack9995(light.read(at).x);\n"
    "    float has = luma(there);\n"
    "    if (has > cap) {\n"
    "        light.write(uint4(pack9995(there * (cap / has)), 0u, 0u, 0u), at);\n"
    "    } else if (s.reflect_least > 0.0f) {\n"
    "        float3 around = mix(seen_there, cells[CELLS].xyz, s.mean_part) * s.level;\n"
    "        if (luma(around) < luma(cells[FLOOR_AT].xyz)) around = cells[FLOOR_AT].xyz;\n"
    "        float3 least = around * s.reflect_least;\n"
    "        if (has < luma(least)) light.write(uint4(pack9995(least), 0u, 0u, 0u), at);\n"
    "    }\n"
    "}\n";

static id<MTLComputePipelineState> ambient_pipeline(u64 pass)
{
    static id<MTLComputePipelineState> made[7];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        ambient_cells = [device newBufferWithLength:(2 * 2304 + 2) * 16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        ambient_points = [device newBufferWithLength:160 * 90 * 48 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (ambient_cells) memset(ambient_cells.contents, 0, ambient_cells.length);
        if (ambient_points) memset(ambient_points.contents, 0, ambient_points.length);
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:AMBIENT_SOURCE] options:nil error:&e];
        if (!l) fprintf(stderr, "gdkrt_metal: ambient library failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        static NSString *names[7] = {@"ambient_keep", @"ambient_mean", @"ambient_place", @"ambient_gather", @"ambient_raise", @"ambient_air", @"ambient_hold"};
        for (int i = 0; i < 7; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "gdkrt_metal: ambient[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return pass < 7 ? made[pass] : nil;
}

static id<MTLComputePipelineState> clamp_batch_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "gdkrt_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, flags;
};
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    [compute setComputePipelineState:p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// What the converter's emulated stages read at buffer 5 (object and mesh).
struct __attribute__((packed)) draw_info {
    uint16_t index_type;
    uint8_t topology, threads_per_patch;
    uint16_t primitives_per_mesh_group, object_group_vertices, mesh_group_primitives;
    uint16_t geometry_instances, patches_per_object_group, control_points;
    uint64_t index_buffer;
};
_Static_assert(sizeof(struct draw_info) == 24, "the converter's draw info is 24 bytes");

static float as_float(u64 bits)
{
    uint32_t b = (uint32_t)bits;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// The stages a fence or barrier waits for or covers in a render pass.
static const MTLRenderStages ALL_RENDER = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;

// Report the first few command buffers that caused GPU errors (not the victims
// of an earlier fault, code 1).
static void report_error(id<MTLCommandBuffer> done, u64 serial)
{
    static _Atomic u64 said, said_code1;
    NSError *e = done.error;
    if (e.code == 1) {
        if (atomic_fetch_add(&said_code1, 1) >= 4) return;
    } else if (atomic_fetch_add(&said, 1) >= 10) {
        return;
    }
    say_memory("a GPU error");
    fprintf(stderr, "gdkrt_metal: command buffer %llu failed: code %ld, %s\n", serial, (long)e.code,
            e.localizedDescription.UTF8String ?: "?");
}

// 7: encodes one stream into one command buffer and commits it. `serial`
// gets the number the completion word reaches when the GPU has finished it.
// `bad` names the word where decoding stopped, when it did.
struct submit_args { u64 stream, words, ok, serial, bad; };
static NTSTATUS submit(void *p)
{
    struct submit_args *a = p;
    @autoreleasepool {
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        // Encoded and committed under the submit lock, in one piece: fence
        // waits are ordered as encoded (see `present`).
        pthread_mutex_lock(&submit_lock);
        id<MTLCommandBuffer> commands = [queue commandBufferWithUnretainedReferences];
        // Pass timestamps for this command buffer (see `struct pass_times`): two samples a pass.
        id<MTLCounterSampleBuffer> pt_buffer = nil;
        uint8_t *pt_kind = NULL;
        uint32_t *pt_count = NULL;
        u64 *pt_pipe = NULL, *pt_key = NULL;
        u64 pt_used = 0;
        long pt_compute = -1, pt_render = -1;
        if (stats_enabled() && atomic_fetch_add(&ptimes_calls, 1) % 16 == 0 && timestamp_set()) {
            MTLCounterSampleBufferDescriptor *sd = [MTLCounterSampleBufferDescriptor new];
            sd.counterSet = timestamp_set();
            sd.storageMode = MTLStorageModeShared;
            sd.sampleCount = PT_SAMPLES;
            pt_buffer = [device newCounterSampleBufferWithDescriptor:sd error:nil];
            if (pt_buffer) {
                pt_kind = calloc(PT_SAMPLES / 2, 1);
                pt_count = calloc(PT_SAMPLES / 2, sizeof(uint32_t));
                pt_key = calloc(PT_SAMPLES / 2, sizeof(u64));
                pt_pipe = stats_level() >= 2 ? calloc(PT_SAMPLES / 2, sizeof(u64)) : NULL;
            }
        }
        id<MTLComputeCommandEncoder> compute = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLRenderCommandEncoder> render = nil;
        u64 cur_cpipe = 0, cur_ch0 = 0, cur_ch1 = 0;
        int cur_ctlab = 0, cur_rtlab[4] = {0, 0, 0, 0};
        u64 cur_rpipe = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        int compute_dirty = 0, render_dirty = 0, rect_expanded_next = 0;
        // Serial compute encoders match D3DMetal (`[commands computeCommandEncoder]`)
        // and prevent races when a title dispatches back-to-back compute passes
        // on the same UAV without an intervening UAV barrier.
        // `METAL_SERIAL_COMPUTE=0` opts back into concurrent dispatch (the picture goes
        // wrong: docs/macos.md). `=pipeline` (from macbox-gdk bf161693, its default): concurrent
        // encoders with a barrier whenever the pipeline changes, so that only consecutive
        // dispatches of one program may overlap. Tried on 2 December: a barrier before every
        // dispatch after the first in a concurrent encoder measured the same as serial (43.3 ms
        // against 42.2 and 43.4), so the gain of `=pipeline` is those overlaps; and telling
        // Metal that thread groups are a multiple of the execution width gained nothing.
        static int serial_compute = -1;
        if (serial_compute < 0) {
            const char *v = getenv("METAL_SERIAL_COMPUTE");
            serial_compute = v && strcmp(v, "pipeline") == 0 ? 2 : (!v || strcmp(v, "0") != 0);
        }
        static id<MTLDepthStencilState> default_depth = nil;
        if (!default_depth) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionAlways;
            dd.depthWriteEnabled = NO;
            default_depth = [device newDepthStencilStateWithDescriptor:dd];
        }
        int st_on = stats_enabled();
        u64 st_cenc = 0, st_renc = 0, st_benc = 0;
        u64 st_disp = 0, st_draw = 0, st_mesh = 0;
        u64 st_icb = 0, st_icc = 0, st_irb = 0, st_irc = 0;
        u64 st_bc = 0, st_br = 0, st_amb = 0, st_sdepth = 0, st_cuav = 0, st_rcom = 0;
        u64 st_resumed = 0, st_empty = 0, st_small = 0;
        u64 prev_pass_key[2] = {0, 0}, pass_mark = 0, compute_mark = 0;
        u64 pass_w = 0, pass_h = 0;
#define RESET_COMPUTE_CACHE() do { cur_cpipe = 0; cur_ch0 = 0; cur_ch1 = 0; cur_ctlab = 0; } while (0)
#define RESET_RENDER_CACHE() do { cur_rpipe = 0; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); memset(cur_rtlab, 0, sizeof(cur_rtlab)); cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; } while (0)
#define END_COMPUTE if (compute) { if (st_disp + st_icc - compute_mark <= 2) st_small++; if (pt_compute >= 0) { pt_count[pt_compute] = (uint32_t)(st_disp + st_icc - compute_mark); pt_compute = -1; } [compute updateFence:fence]; [compute endEncoding]; compute = nil; compute_dirty = 0; RESET_COMPUTE_CACHE(); }
#define END_BLIT if (blit) { [blit updateFence:fence]; [blit endEncoding]; blit = nil; }
#define END_RENDER if (render) { if (st_draw + st_mesh + st_irc == pass_mark) st_empty++; if (pt_render >= 0) { pt_count[pt_render] = (uint32_t)(st_draw + st_mesh + st_irc - pass_mark); pt_render = -1; } [render updateFence:fence afterStages:ALL_RENDER]; [render endEncoding]; render = nil; render_dirty = 0; rect_expanded_next = 0; pass_w = 0; pass_h = 0; RESET_RENDER_CACHE(); }
#define COMPUTE if (!compute) { END_BLIT END_RENDER \
            if (pt_buffer && pt_used + 2 <= PT_SAMPLES) { \
                MTLComputePassDescriptor *cd = [MTLComputePassDescriptor computePassDescriptor]; \
                cd.dispatchType = serial_compute == 1 ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                cd.sampleBufferAttachments[0].sampleBuffer = pt_buffer; \
                cd.sampleBufferAttachments[0].startOfEncoderSampleIndex = pt_used; \
                cd.sampleBufferAttachments[0].endOfEncoderSampleIndex = pt_used + 1; \
                pt_compute = (long)(pt_used / 2); pt_kind[pt_compute] = 0; pt_used += 2; \
                compute = [commands computeCommandEncoderWithDescriptor:cd]; \
            } else \
            compute = [commands computeCommandEncoderWithDispatchType:serial_compute == 1 ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent]; \
            [compute waitForFence:fence]; st_cenc++; compute_mark = st_disp + st_icc; }
#define BLIT if (!blit) { END_COMPUTE END_RENDER \
            if (pt_buffer && pt_used + 2 <= PT_SAMPLES) { \
                MTLBlitPassDescriptor *bd = [MTLBlitPassDescriptor blitPassDescriptor]; \
                bd.sampleBufferAttachments[0].sampleBuffer = pt_buffer; \
                bd.sampleBufferAttachments[0].startOfEncoderSampleIndex = pt_used; \
                bd.sampleBufferAttachments[0].endOfEncoderSampleIndex = pt_used + 1; \
                pt_kind[pt_used / 2] = 2; pt_used += 2; \
                blit = [commands blitCommandEncoderWithDescriptor:bd]; \
            } else \
            blit = [commands blitCommandEncoder]; \
            [blit waitForFence:fence]; st_benc++; }
        // Indirect commands + TLAB arguments: pre-size pooled scratch and TLAB
        // shared buffers in one pass so dispatches/draws use `setBufferOffset:`
        // instead of per-call `setBytes:`.
        u64 indirect = 0, scratch_bytes = 16, tlab_bytes = 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0, sync_depth_max_bytes = 0;
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            if (l == 0) break;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                tlab_bytes += (w[i + 3] + 15) & ~15ull;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 rec_bytes = w[i + 1] >= 4 ? 32 : 20;
                scratch_bytes += ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                if (w[i + 1] == 2) tlab_bytes += (w[i + 13] + 15) & ~15ull;
            } else if (k == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                rect_expands++;
                u64 out_b = w[i + 5] * 6ull * (w[i + 4] & 0xffffffffu);
                rect_scratch_bytes += (out_b + 15) & ~15ull;
            } else if (k == K_SYNC_DEPTH && l == 6) {
                u64 smode = w[i + 1];
                if (smode == 0 || smode == 2 || smode == 4) {
                    u64 sw = w[i + 4], sh = w[i + 5];
                    u64 sbpp = (smode == 4) ? 1 : 4;
                    u64 sbpr = ((sw * sbpp) + 255ull) & ~255ull;
                    u64 sb = sbpr * sh;
                    if (sb > sync_depth_max_bytes) sync_depth_max_bytes = sb;
                }
            }
            i += l;
        }
        static u64 rect_ring_serial[16], depth_ring_serial[16];
        static __strong id<MTLBuffer> rect_ring_buf[16], depth_ring_buf[16];
        static u64 scratch_serial[32];
        static __strong id<MTLBuffer> scratch_buf[32];
        id<MTLBuffer> scratch = nil;
        int scratch_slot = -1, rect_slot = -1, depth_slot = -1;
        u64 *clamped_at = NULL, scratch_used = 16, indirect_seen = 0;
        u64 done_serial = (indirect || tlab_bytes || rect_scratch_bytes || sync_depth_max_bytes) ? event.signaledValue : 0;
        id<MTLBuffer> rect_scratch = rect_scratch_bytes > 0
            ? acquire_private_scratch(rect_ring_buf, rect_ring_serial, 16, rect_scratch_bytes, done_serial, &rect_slot)
            : nil;
        id<MTLBuffer> depth_scratch = sync_depth_max_bytes > 0
            ? acquire_private_scratch(depth_ring_buf, depth_ring_serial, 16, sync_depth_max_bytes, done_serial, &depth_slot)
            : nil;
        u64 *rect_offs = rect_expands ? calloc(rect_expands, sizeof(u64)) : NULL;
        u64 rect_scratch_used = 0, rect_seen = 0, rect_prepped = 0;
        if (indirect) {
            for (int i = 0; i < 32; i++) {
                if (scratch_buf[i] && scratch_serial[i] <= done_serial && scratch_buf[i].length >= scratch_bytes) {
                    scratch = scratch_buf[i];
                    scratch_slot = i;
                    break;
                }
            }
            if (!scratch) {
                u64 want = (scratch_bytes + 65535) & ~65535ull;
                scratch = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (scratch) {
                    for (int i = 0; i < 32; i++) {
                        if (!scratch_buf[i] || scratch_serial[i] <= done_serial) {
                            scratch_buf[i] = scratch;
                            scratch_slot = i;
                            break;
                        }
                    }
                }
            }
            if (scratch) memset(scratch.contents, 0, 16);
            clamped_at = calloc(indirect, sizeof(u64));
        }
        static u64 tlab_serial[32];
        static __strong id<MTLBuffer> tlab_buf[32];
        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        u64 tlab_cap = 0, tlab_used = 0;
        int tlab_slot = -1;
        if (tlab_bytes) {
            for (int i = 0; i < 32; i++) {
                if (tlab_buf[i] && tlab_serial[i] <= done_serial && tlab_buf[i].length >= tlab_bytes) {
                    tlab = tlab_buf[i];
                    tlab_slot = i;
                    break;
                }
            }
            if (!tlab) {
                u64 want = (tlab_bytes + 262143) & ~262143ull;
                if (want < 1048576) want = 1048576;
                tlab = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (tlab) {
                    for (int i = 0; i < 32; i++) {
                        if (!tlab_buf[i] || tlab_serial[i] <= done_serial) {
                            tlab_buf[i] = tlab;
                            tlab_slot = i;
                            break;
                        }
                    }
                }
            }
            if (tlab) {
                tlab_ptr = (uint8_t *)tlab.contents;
                tlab_cap = tlab.length;
            }
        }
        u64 at = 0;
        int ok = 1;
        while (at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                u64 k = indirect_seen++, records = o[4];
                if (!records) { rect_expanded_next = 0; break; }
                u64 off = ~0ull;
                if (o[0] == 2) {
                    COMPUTE
                    if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        // Batch all kind-2 K_INDIRECTs within the same barrier-free compute
                        // region (K_DISPATCH without an intervening K_BARRIER cannot write an
                        // INDIRECT_ARGUMENT buffer under D3D12 rules), cutting encoder splits.
                        u64 n_jobs = 0;
                        for (u64 si = at, sk = k; si < a->words;) {
                            u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                            if (sl == 0) break;
                            if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                if (!clamped_at[sk] && w[si + 5] && w[si + 2]) n_jobs++;
                                sk++;
                            } else if (skind == K_DISPATCH && sl == 12) {
                                // Barrier-free compute dispatch: safe to look past.
                            } else {
                                break;
                            }
                            si += sl;
                        }
                        if (n_jobs > 0) {
                            u64 jobs_off = scratch_used;
                            scratch_used += n_jobs * sizeof(struct clamp_job);
                            struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                            u64 ji = 0;
                            for (u64 si = at, sk = k; si < a->words && ji < n_jobs;) {
                                u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                                if (sl == 0) break;
                                if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                    const u64 *co = w + si + 1;
                                    if (!clamped_at[sk] && co[4] && co[1]) {
                                        u64 out_off = scratch_used;
                                        scratch_used += (co[4] * 20 + 15) & ~15ull;
                                        __unsafe_unretained id<MTLBuffer> inb = OBJ(co[1]);
                                        __unsafe_unretained id<MTLBuffer> cntb = co[5] ? OBJ(co[5]) : nil;
                                        jobs[ji++] = (struct clamp_job){
                                            .in_gpu = inb.gpuAddress + co[2],
                                            .count_gpu = cntb ? (cntb.gpuAddress + co[6]) : 0,
                                            .out_off = (uint32_t)out_off,
                                            .kind = 2,
                                            .stride = (uint32_t)co[3],
                                            .records = (uint32_t)co[4],
                                            .counted = co[5] != 0,
                                            .widest = (uint32_t)co[7],
                                            .vertices = 0,
                                            .flags = (uint32_t)(co[7] >> 32),
                                        };
                                        clamped_at[sk] = out_off;
                                    }
                                    sk++;
                                } else if (skind == K_DISPATCH && sl == 12) {
                                    // Barrier-free compute dispatch: keep scanning.
                                } else {
                                    break;
                                }
                                si += sl;
                            }
                            if (compute_dirty) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                            }
                            dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                            st_icb++;
                            // End and restart the compute encoder so the indirect command
                            // processor waits on the MTLFence before reading clamped args
                            // from `scratch` (`MTLBarrierScopeBuffers` only orders shader
                            // buffer reads, not indirect dispatch fetches).
                            // Tried on 2 December with a barrier in place of the restart, in
                            // serial encoders: GPU errors within seconds (the fetch read
                            // arguments that were not clamped yet), so the restart stays.
                            // Tried again in concurrent encoders with a barrier on the scratch
                            // buffer itself (as BareMetalVI's gate does, whose output buffer is
                            // private and tracked where this one is shared and untracked): GPU
                            // errors again.
                            END_COMPUTE
                            COMPUTE
                        }
                        off = clamped_at[k] ? clamped_at[k] : ~0ull;
                    }
                    if (off == ~0ull) break;
                    if (pt_pipe) {
                        END_COMPUTE
                        COMPUTE
                        if (pt_compute >= 0) pt_pipe[pt_compute] = o[8];
                    }
                    if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        st_bc++;
                        compute_dirty = 0;
                    }
                    if (cur_cpipe != o[8]) { [compute setComputePipelineState:OBJ(o[8])]; cur_cpipe = o[8]; }
                    if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                    if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                    if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                        u64 toff = tlab_used;
                        memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                        tlab_used += (o[12] + 15) & ~15ull;
                        if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                        else [compute setBufferOffset:toff atIndex:2];
                    } else {
                        [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                        cur_ctlab = 0;
                    }
                    for (u64 r = 0; r < records; r++)
                        [compute dispatchThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:off + 20 * r
                                                 threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                    st_icc += records;
                    compute_dirty = 1;
                    break;
                }
                if (!render) { ok = 0; break; }
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) { rect_expanded_next = 0; break; }
                render_dirty = 1;
                st_irc += records;
                if (o[0] == 4 || o[0] == 5) {
                    uint32_t vertices = (uint32_t)o[8], prims = (uint32_t)o[9];
                    if (!vertices || !prims) break;
                    struct draw_info info = {
                        .index_type = (uint16_t)(o[0] == 5 ? o[11] : 0), .topology = 3,
                        .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                        .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[10] ? o[10] : 1),
                        .index_buffer = o[0] == 5 ? o[12] : 0,
                    };
                    [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                    [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 32 * r;
                        [render setObjectBuffer:scratch offset:rec atIndex:4];
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec + 20
                                           threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                    }
                    break;
                }
                for (u64 r = 0; r < records; r++) {
                    u64 rec = off + 20 * r;
                    if (o[0] == 0 || (o[0] == 1 && rect_expanded_next))
                        [render drawPrimitives:(MTLPrimitiveType)o[8] indirectBuffer:scratch indirectBufferOffset:rec];
                    else if (o[0] == 1)
                        [render drawIndexedPrimitives:(MTLPrimitiveType)o[8] indexType:o[9] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                          indexBuffer:OBJ(o[10]) indexBufferOffset:o[11] indirectBuffer:scratch indirectBufferOffset:rec];
                    else
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec
                                           threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                }
                rect_expanded_next = 0;
                break;
            }
            case K_DISPATCH:
                if (len != 12) { ok = 0; break; }
                if (pt_pipe) { END_COMPUTE }
                COMPUTE
                if (pt_pipe && pt_compute >= 0) pt_pipe[pt_compute] = o[0];
                if (compute_dirty && serial_compute == 2 && cur_cpipe && (cur_cpipe != o[0] || o[5] >> 63)) {
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    st_bc++;
                    compute_dirty = 0;
                }
                if (cur_cpipe != o[0]) { [compute setComputePipelineState:OBJ(o[0])]; cur_cpipe = o[0]; }
                if (o[1] && cur_ch0 != o[1]) { [compute setBuffer:OBJ(o[1]) offset:0 atIndex:0]; cur_ch0 = o[1]; }
                if (o[2] && cur_ch1 != o[2]) { [compute setBuffer:OBJ(o[2]) offset:0 atIndex:1]; cur_ch1 = o[2]; }
                if (tlab_ptr && o[4] && tlab_used + o[4] <= tlab_cap) {
                    u64 toff = tlab_used;
                    memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[3], o[4]);
                    tlab_used += (o[4] + 15) & ~15ull;
                    if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                    else [compute setBufferOffset:toff atIndex:2];
                } else {
                    [compute setBytes:(const void *)(uintptr_t)o[3] length:o[4] atIndex:2];
                    cur_ctlab = 0;
                }
                [compute dispatchThreadgroups:MTLSizeMake(o[5] & 0xffffffffu, o[6], o[7])
                        threadsPerThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                st_disp++;
                compute_dirty = 1;
                break;
            case K_BARRIER:
                // Inside a compute encoder or a render pass, a memory barrier;
                // skip redundant barriers with no intervening work (new encoders
                // already synchronized via `waitForFence:`).
                if (compute && compute_dirty) {
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    st_bc++;
                    compute_dirty = 0;
                }
                if (render && render_dirty) {
                    [render memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                                       afterStages:ALL_RENDER
                                      beforeStages:ALL_RENDER];
                    st_br++;
                    render_dirty = 0;
                }
                END_BLIT
                break;
            case K_COPY:
                if (len != 6) { ok = 0; break; }
                BLIT
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] toBuffer:OBJ(o[2]) destinationOffset:o[3] size:o[4]];
                break;
            case K_FILL:
                if (len != 5) { ok = 0; break; }
                BLIT
                [blit fillBuffer:OBJ(o[0]) range:NSMakeRange(o[1], o[2]) value:(uint8_t)o[3]];
                break;
            case K_PASS: {
                if (len != 53) { ok = 0; break; }
                END_BLIT
                END_RENDER
                // The pass's indirect draws, clamped in one batched compute dispatch before it starts.
                if (clamped_at && scratch) {
                    u64 n_jobs = 0;
                    for (u64 i = at + len; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff;
                        if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                        if ((h & 0xffff) == K_INDIRECT && l == 17 && w[i + 1] != 2 && w[i + 5] && w[i + 2]) n_jobs++;
                        i += l;
                    }
                    if (n_jobs > 0) {
                        u64 jobs_off = scratch_used;
                        scratch_used += n_jobs * sizeof(struct clamp_job);
                        struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                        u64 ji = 0;
                        for (u64 i = at + len, k = indirect_seen; i < a->words && ji < n_jobs;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_INDIRECT && l == 17) {
                                const u64 *c = w + i + 1;
                                if (c[0] != 2 && c[4] && c[1]) {
                                    u64 rec_bytes = c[0] >= 4 ? 32 : 20;
                                    u64 out_off = scratch_used;
                                    scratch_used += (c[4] * rec_bytes + 15) & ~15ull;
                                    __unsafe_unretained id<MTLBuffer> inb = OBJ(c[1]);
                                    __unsafe_unretained id<MTLBuffer> cntb = c[5] ? OBJ(c[5]) : nil;
                                    jobs[ji++] = (struct clamp_job){
                                        .in_gpu = inb.gpuAddress + c[2],
                                        .count_gpu = cntb ? (cntb.gpuAddress + c[6]) : 0,
                                        .out_off = (uint32_t)out_off,
                                        .kind = (uint32_t)c[0],
                                        .stride = (uint32_t)c[3],
                                        .records = (uint32_t)c[4],
                                        .counted = c[5] != 0,
                                        .widest = (uint32_t)c[7],
                                        .vertices = (uint32_t)(c[0] >= 4 ? c[8] : 0),
                                        .flags = (uint32_t)(c[7] >> 32),
                                    };
                                    clamped_at[k] = out_off;
                                }
                                k++;
                            }
                            i += l;
                        }
                        COMPUTE
                        if (compute_dirty) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            compute_dirty = 0;
                        }
                        dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                        st_irb++;
                        RESET_COMPUTE_CACHE();
                    }
                    // GPU-side indirect RECTANGLE_LIST vertex expansion right after clamping.
                    if (rect_scratch && rect_offs) {
                        u64 n_rects_pass = 0;
                        for (u64 i = at + len; i < a->words;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) n_rects_pass++;
                            i += l;
                        }
                        if (n_rects_pass > 0) {
                            id<MTLComputePipelineState> ep = expand_rects_pipeline(0);
                            id<MTLComputePipelineState> rp = expand_rects_pipeline(1);
                            COMPUTE
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff;
                                if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                                if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                                    // Find the immediately following K_INDIRECT's clamped slot `k` and rewrite once.
                                    u64 group_start = i, group_end = i;
                                    u64 min_max_rects = ~0ull;
                                    uint32_t group_indexed = 0;
                                    while (group_end < a->words) {
                                        u64 gh = w[group_end], gl = (gh >> 16) & 0xffff;
                                        if (gl == 0 || (gh & 0xffff) != K_EXPAND_RECTS_INDIRECT || gl < 9) break;
                                        if (w[group_end + 5] < min_max_rects) min_max_rects = w[group_end + 5];
                                        if ((w[group_end + 1] >> 33) & 1u) group_indexed = 1;
                                        group_end += gl;
                                    }
                                    u64 args_off = (k < indirect) ? clamped_at[k] : 0;
                                    for (u64 gi = group_start; gi < group_end;) {
                                        u64 gl = (w[gi] >> 16) & 0xffff;
                                        const u64 *ro = w + gi + 1;
                                        u64 stride = ro[3] & 0xffffffffu, src_verts = ro[3] >> 32;
                                        u64 max_rects = ro[4], elen = ro[5];
                                        uint32_t is_idx = (uint32_t)((ro[0] >> 33) & 1u);
                                        uint32_t wide_idx = (uint32_t)((ro[0] >> 32) & 1u);
                                        if (elen > 16) elen = 16;
                                        u64 out_b = (max_rects * 6ull * stride + 15) & ~15ull;
                                        u64 out_off = rect_scratch_used;
                                        rect_scratch_used += out_b;
                                        if (rect_prepped < rect_expands) rect_offs[rect_prepped++] = out_off;
                                        if (ep && args_off && ro[1] && (!is_idx || ro[6]) && max_rects > 0 && stride > 0) {
                                            struct rect_expand_params prm = {0};
                                            prm.stride = (uint32_t)stride;
                                            prm.max_rects = (uint32_t)max_rects;
                                            prm.elems_len = (uint32_t)elen;
                                            prm.indexed = is_idx ? (wide_idx ? 2u : 1u) : 0u;
                                            prm.src_verts = (uint32_t)src_verts;
                                            for (u64 ei = 0; ei < elen; ei++) {
                                                u64 ew = ro[8 + ei];
                                                prm.elem_off[ei] = (uint32_t)(ew & 0xffffffffu);
                                                prm.elem_kind[ei] = (uint32_t)((ew >> 32) & 0xffu);
                                                prm.elem_n[ei] = (uint32_t)((ew >> 40) & 0xffu);
                                            }
                                            [compute setComputePipelineState:ep];
                                            [compute setBuffer:scratch offset:args_off atIndex:0];
                                            [compute setBuffer:OBJ(ro[1]) offset:ro[2] atIndex:1];
                                            [compute setBuffer:rect_scratch offset:out_off atIndex:2];
                                            [compute setBytes:&prm length:sizeof(prm) atIndex:3];
                                            [compute setBuffer:(is_idx ? OBJ(ro[6]) : scratch) offset:(is_idx ? ro[7] : 0) atIndex:4];
                                            [compute dispatchThreadgroups:MTLSizeMake((max_rects + 63) / 64, 1, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        }
                                        gi += gl;
                                    }
                                    if (rp && args_off && min_max_rects != ~0ull) {
                                        struct rect_rewrite_params rw = { (uint32_t)min_max_rects, group_indexed };
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                        [compute setComputePipelineState:rp];
                                        [compute setBuffer:scratch offset:args_off atIndex:0];
                                        [compute setBytes:&rw length:sizeof(rw) atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    }
                                    RESET_COMPUTE_CACHE();
                                    i = group_end;
                                    continue;
                                }
                                if ((h & 0xffff) == K_INDIRECT && l == 17) k++;
                                i += l;
                            }
                        }
                    }
                }
                END_COMPUTE
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                static const MTLLoadAction loads[3] = {MTLLoadActionLoad, MTLLoadActionClear, MTLLoadActionDontCare};
                static const MTLStoreAction stores[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                for (int i = 0; i < 8; i++) {
                    const u64 *c = o + 5 * i;
                    if (!c[0]) continue;
                    __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = pass.colorAttachments[i];
                    __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                    d.texture = ct;
                    d.level = c[1] & 0xffff;
                    // A 3D texture's slices are its depth planes.
                    if (ct.textureType == MTLTextureType3D) d.depthPlane = c[1] >> 16 & 0xffff;
                    else d.slice = c[1] >> 16 & 0xffff;
                    d.loadAction = loads[(c[2] & 0xff) % 3];
                    d.storeAction = stores[(c[2] >> 8 & 0xff) % 2];
                    d.clearColor = MTLClearColorMake(as_float(c[3]), as_float(c[3] >> 32), as_float(c[4]), as_float(c[4] >> 32));
                }
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
                    da.texture = OBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = dp[1] >> 16 & 0xffff;
                    da.loadAction = loads[(dp[2] & 0xff) % 3];
                    da.storeAction = stores[(dp[2] >> 8 & 0xff) % 2];
                    da.clearDepth = as_float(dp[3]);
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                    sa.texture = OBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = st[1] >> 16 & 0xffff;
                    sa.loadAction = loads[(st[2] & 0xff) % 3];
                    sa.storeAction = stores[(st[2] >> 8 & 0xff) % 2];
                    sa.clearStencil = (uint32_t)st[3];
                }
                // A pass with no attachment (rasterizing for its side effects)
                // needs its size and sample count given.
                pass.renderTargetWidth = o[48];
                pass.renderTargetHeight = o[49];
                pass.defaultRasterSampleCount = o[50] ? o[50] : 1;
                if (o[51] > 1) pass.renderTargetArrayLength = o[51];
                if (pt_buffer && pt_used + 4 <= PT_SAMPLES) {
                    // Two slots: the pass's start and end, then (kind 9) the end of its
                    // vertex-side stages and the start of its fragment stage.
                    __unsafe_unretained MTLRenderPassSampleBufferAttachmentDescriptor *sa = pass.sampleBufferAttachments[0];
                    sa.sampleBuffer = pt_buffer;
                    sa.startOfVertexSampleIndex = pt_used;
                    sa.endOfVertexSampleIndex = pt_used + 2;
                    sa.startOfFragmentSampleIndex = pt_used + 3;
                    sa.endOfFragmentSampleIndex = pt_used + 1;
                    pt_render = (long)(pt_used / 2); pt_kind[pt_render] = 1; pt_kind[pt_render + 1] = 9;
                    u64 colours = 0, cleared = 0;
                    for (int c = 0; c < 8; c++) if (o[5 * c]) { colours++; cleared |= (o[5 * c + 2] & 0xff) == 1; }
                    if (o[40]) cleared |= (o[42] & 0xff) == 1;
                    pt_key[pt_render] = (o[48] & 0x3fff) | (o[49] & 0x3fff) << 14 | colours << 28 | (u64)(o[40] != 0) << 32 | cleared << 33;
                    pt_used += 4;
                }
                render = [commands renderCommandEncoderWithDescriptor:pass];
                if (!render) { ok = 0; break; }
                st_renc++;
                pass_mark = st_draw + st_mesh + st_irc;
                {
                    // The same first colour target and depth target as the pass before, both loaded.
                    u64 key0 = o[0], key1 = o[40];
                    int loaded = (!o[0] || (o[2] & 0xff) % 3 == 0) && (!o[40] || (o[42] & 0xff) % 3 == 0);
                    if ((key0 || key1) && key0 == prev_pass_key[0] && key1 == prev_pass_key[1] && loaded) st_resumed++;
                    prev_pass_key[0] = key0; prev_pass_key[1] = key1;
                }
                RESET_RENDER_CACHE();
                [render waitForFence:fence beforeStages:ALL_RENDER];
                pass_w = o[48];
                pass_h = o[49];
                break;
            }
            case K_END_PASS:
                END_RENDER
                break;
            case K_RENDER_PIPELINE:
                if (len != 3 || !render) { ok = 0; break; }
                if (cur_rpipe != o[0]) { [render setRenderPipelineState:OBJ(o[0])]; cur_rpipe = o[0]; }
                if (cur_rdstate != o[1]) { [render setDepthStencilState:o[1] ? OBJ(o[1]) : default_depth]; cur_rdstate = o[1]; }
                break;
            case K_RASTER:
                if (len != 8 || !render) { ok = 0; break; }
                if (!cur_has_raster || memcmp(cur_raster, o, sizeof(cur_raster)) != 0) {
                    memcpy(cur_raster, o, sizeof(cur_raster));
                    cur_has_raster = 1;
                    [render setCullMode:(MTLCullMode)o[0]];
                    [render setFrontFacingWinding:(MTLWinding)o[1]];
                    [render setTriangleFillMode:(MTLTriangleFillMode)o[2]];
                    [render setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    [render setDepthClipMode:(MTLDepthClipMode)o[6]];
                }
                break;
            case K_VIEWPORTS: {
                if (len < 2 || !render || len != 2 + 3 * o[0] || o[0] > 16) { ok = 0; break; }
                MTLViewport v[16];
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *x = o + 1 + 3 * i;
                    v[i] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                         as_float(x[2]), as_float(x[2] >> 32)};
                }
                [render setViewports:v count:o[0]];
                break;
            }
            case K_SCISSORS: {
                if (len < 2 || !render || len != 2 + 2 * o[0] || o[0] > 16) { ok = 0; break; }
                MTLScissorRect r[16];
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *x = o + 1 + 2 * i;
                    NSUInteger sx = (NSUInteger)(x[0] & 0xffffffff), sy = (NSUInteger)(x[0] >> 32);
                    NSUInteger sw = (NSUInteger)(x[1] & 0xffffffff), sh = (NSUInteger)(x[1] >> 32);
                    if (pass_w && sx > pass_w) sx = pass_w;
                    if (pass_h && sy > pass_h) sy = pass_h;
                    if (pass_w && sx + sw > pass_w) sw = pass_w - sx;
                    if (pass_h && sy + sh > pass_h) sh = pass_h - sy;
                    r[i] = (MTLScissorRect){sx, sy, sw, sh};
                }
                [render setScissorRects:r count:o[0]];
                break;
            }
            case K_BLEND_COLOR:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_blend || cur_blend[0] != o[0] || cur_blend[1] != o[1]) {
                    cur_blend[0] = o[0]; cur_blend[1] = o[1]; cur_has_blend = 1;
                    [render setBlendColorRed:as_float(o[0]) green:as_float(o[0] >> 32) blue:as_float(o[1]) alpha:as_float(o[1] >> 32)];
                }
                break;
            case K_STENCIL_REF:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_sref || cur_sref[0] != o[0] || cur_sref[1] != o[1]) {
                    cur_sref[0] = o[0]; cur_sref[1] = o[1]; cur_has_sref = 1;
                    [render setStencilFrontReferenceValue:(uint32_t)o[0] backReferenceValue:(uint32_t)o[1]];
                }
                break;
            case K_ARGS: {
                if (len != 6 || !render) { ok = 0; break; }
                const void *bytes = (const void *)(uintptr_t)o[1];
                int use_tlab = (tlab_ptr && o[2] && tlab_used + o[2] <= tlab_cap);
                u64 toff = 0;
                if (use_tlab) {
                    toff = tlab_used;
                    memcpy(tlab_ptr + toff, bytes, o[2]);
                    tlab_used += (o[2] + 15) & ~15ull;
                }
                switch (o[0]) {
                case 0:
                    if (o[3] && cur_rh[0][0] != o[3]) { [render setVertexBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[0][0] = o[3]; }
                    if (o[4] && cur_rh[0][1] != o[4]) { [render setVertexBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[0][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[0]) { [render setVertexBuffer:tlab offset:toff atIndex:2]; cur_rtlab[0] = 1; }
                        else [render setVertexBufferOffset:toff atIndex:2];
                    } else { [render setVertexBytes:bytes length:o[2] atIndex:2]; cur_rtlab[0] = 0; }
                    break;
                case 1:
                    if (o[3] && cur_rh[1][0] != o[3]) { [render setFragmentBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[1][0] = o[3]; }
                    if (o[4] && cur_rh[1][1] != o[4]) { [render setFragmentBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[1][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[1]) { [render setFragmentBuffer:tlab offset:toff atIndex:2]; cur_rtlab[1] = 1; }
                        else [render setFragmentBufferOffset:toff atIndex:2];
                    } else { [render setFragmentBytes:bytes length:o[2] atIndex:2]; cur_rtlab[1] = 0; }
                    break;
                case 2:
                    if (o[3] && cur_rh[2][0] != o[3]) { [render setMeshBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[2][0] = o[3]; }
                    if (o[4] && cur_rh[2][1] != o[4]) { [render setMeshBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[2][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[2]) { [render setMeshBuffer:tlab offset:toff atIndex:2]; cur_rtlab[2] = 1; }
                        else [render setMeshBufferOffset:toff atIndex:2];
                    } else { [render setMeshBytes:bytes length:o[2] atIndex:2]; cur_rtlab[2] = 0; }
                    break;
                case 3:
                    if (o[3] && cur_rh[3][0] != o[3]) { [render setObjectBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[3][0] = o[3]; }
                    if (o[4] && cur_rh[3][1] != o[4]) { [render setObjectBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[3][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[3]) { [render setObjectBuffer:tlab offset:toff atIndex:2]; cur_rtlab[3] = 1; }
                        else [render setObjectBufferOffset:toff atIndex:2];
                    } else { [render setObjectBytes:bytes length:o[2] atIndex:2]; cur_rtlab[3] = 0; }
                    break;
                default:
                    ok = 0;
                }
                break;
            }
            case K_DRAW:
                if (len != 6 || !render) { ok = 0; break; }
                render_dirty = 1;
                st_draw++;
                [render drawPrimitives:(MTLPrimitiveType)o[0] vertexStart:o[1] vertexCount:o[2] instanceCount:o[3] baseInstance:o[4]];
                break;
            case K_DRAW_INDEXED:
                if (len != 9 || !render) { ok = 0; break; }
                render_dirty = 1;
                st_draw++;
                [render drawIndexedPrimitives:(MTLPrimitiveType)o[0] indexCount:o[1]
                                    indexType:o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                  indexBuffer:OBJ(o[3]) indexBufferOffset:o[4]
                                instanceCount:o[5] baseVertex:(NSInteger)o[6] baseInstance:o[7]];
                break;
            case K_UPLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] sourceBytesPerRow:o[2] sourceBytesPerImage:o[3]
                          sourceSize:MTLSizeMake(o[10], o[11], o[12]) toTexture:OBJ(o[4]) destinationSlice:o[6]
                    destinationLevel:o[5] destinationOrigin:MTLOriginMake(o[7], o[8], o[9])];
                break;
            case K_COPY_TEXTURE:
                if (len != 16) { ok = 0; break; }
                BLIT
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[1] sourceLevel:o[2] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toTexture:OBJ(o[9]) destinationSlice:o[10]
                     destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14])];
                break;
            case K_DOWNLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:OBJ(o[9]) destinationOffset:o[10]
               destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]];
                break;
            case K_VERTEX_BUFFERS: {
                if (len < 2 || !render || len != 2 + 4 * o[0]) { ok = 0; break; }
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *b = o + 1 + 4 * i;
                    [render setVertexBuffer:OBJ(b[1]) offset:b[2] attributeStride:b[3] atIndex:6 + b[0]];
                }
                break;
            }
            case K_DRAW_GEOMETRY: {
                if (len != 11 || !render) { ok = 0; break; }
                uint32_t count = (uint32_t)o[2], instances = (uint32_t)o[3];
                uint32_t vertices = (uint32_t)o[7], prims = (uint32_t)o[8];
                if (!count || !instances || !vertices || !prims) break;
                // {count, instances, first, base instance} drawn, {count,
                // instances, first index, base vertex, base instance} indexed.
                uint32_t args[5] = {count, instances, (uint32_t)o[4], (uint32_t)(o[0] ? o[5] : o[6]), (uint32_t)(o[0] ? o[6] : 0)};
                struct draw_info info = {
                    .index_type = (uint16_t)o[0], .topology = 3,
                    .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                    .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[9] ? o[9] : 1),
                    .index_buffer = o[1],
                };
                [render setObjectBytes:args length:sizeof(args) atIndex:4];
                [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                render_dirty = 1;
                st_mesh++;
                [render drawMeshThreadgroups:MTLSizeMake((count + vertices - 1) / vertices, instances, 1)
                 threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                break;
            }
            case K_DRAW_MESH:
                if (len != 7 || !render) { ok = 0; break; }
                render_dirty = 1;
                st_mesh++;
                [render drawMeshThreadgroups:MTLSizeMake(o[0], o[1], o[2])
                 threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(o[3], o[4], o[5])];
                break;
            case K_SYNC_DEPTH: {
                if (len != 6) { ok = 0; break; }
                u64 mode = o[0], w = o[3], h = o[4];
                if (!o[1] || !o[2] || !w || !h) break;
                st_sdepth++;
                if (mode == 1 || mode == 3 || mode == 5) {
                    // Depth/stencil -> color uint twin: compute read of depth/stencil is valid on Metal.
                    u64 pidx = mode == 1 ? 1 : (mode == 3 ? 2 : 3);
                    __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(pidx);
                    if (!sp) break;
                    COMPUTE
                    if (compute_dirty) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                        compute_dirty = 0;
                    }
                    [compute setComputePipelineState:sp];
                    cur_cpipe = 0;
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setTexture:OBJ(o[2]) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (h + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    int next_read_sync = 0;
                    if (at + len < a->words) {
                        const u64 *nc = o - 1 + len;
                        u64 nh = nc[0];
                        if ((nh & 0xffff) == K_SYNC_DEPTH && ((nh >> 16) & 0xffff) == 6) {
                            u64 nm = nc[1];
                            next_read_sync = (nm == 1 || nm == 3 || nm == 5);
                        }
                    }
                    if (!next_read_sync) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    }
                } else if (mode == 0 || mode == 2 || mode == 4) {
                    // Color uint twin -> depth/stencil: use blit via scratch buffer (Apple Silicon forbids
                    // compute shader writes directly to depth/stencil pixel formats).
                    __unsafe_unretained id<MTLTexture> sv = OBJ(o[1]);
                    __unsafe_unretained id<MTLTexture> dv = OBJ(o[2]);
                    __unsafe_unretained id<MTLTexture> st = sv.parentTexture ?: sv;
                    NSUInteger sl = sv.parentTexture ? sv.parentRelativeLevel : 0;
                    NSUInteger ss = sv.parentTexture ? sv.parentRelativeSlice : 0;
                    __unsafe_unretained id<MTLTexture> dt = dv.parentTexture ?: dv;
                    NSUInteger dl = dv.parentTexture ? dv.parentRelativeLevel : 0;
                    NSUInteger ds = dv.parentTexture ? dv.parentRelativeSlice : 0;
                    MTLPixelFormat dfmt = dt.pixelFormat;
                    MTLBlitOption bopt = MTLBlitOptionNone;
                    if (dfmt == MTLPixelFormatDepth32Float_Stencil8) {
                        bopt = (mode == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
                    }
                    if (mode == 0 && dfmt != MTLPixelFormatDepth16Unorm) {
                        // Upgraded D16 -> Depth32Float / Depth32Float_Stencil8: expand u16 to float32 in scratch.
                        __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(0);
                        u64 bpr = ((w * 4) + 255ull) & ~255ull;
                        u64 bytes = bpr * h;
                        id<MTLBuffer> ds_buf = (sp && depth_scratch && depth_scratch.length >= bytes) ? depth_scratch : nil;
                        if (!ds_buf) break;
                        uint32_t stride = (uint32_t)(bpr / 4);
                        COMPUTE
                        if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        [compute setComputePipelineState:sp];
                        RESET_COMPUTE_CACHE();
                        [compute setTexture:sv atIndex:0];
                        [compute setBuffer:ds_buf offset:0 atIndex:0];
                        [compute setBytes:&stride length:sizeof(stride) atIndex:1];
                        [compute dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        BLIT
                        [blit copyFromBuffer:ds_buf sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bytes
                                  sourceSize:MTLSizeMake(w, h, 1)
                                   toTexture:dt destinationSlice:ds destinationLevel:dl
                           destinationOrigin:MTLOriginMake(0, 0, 0) options:bopt];
                    } else {
                        u64 bpp = (mode == 0) ? 2 : (mode == 2 ? 4 : 1);
                        u64 bpr = ((w * bpp) + 255ull) & ~255ull;
                        u64 bytes = bpr * h;
                        id<MTLBuffer> ds_buf = (depth_scratch && depth_scratch.length >= bytes) ? depth_scratch : nil;
                        if (!ds_buf) break;
                        BLIT
                        [blit copyFromTexture:st sourceSlice:ss sourceLevel:sl
                                 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                                     toBuffer:ds_buf destinationOffset:0
                         destinationBytesPerRow:bpr destinationBytesPerImage:bytes];
                        // Separate write and read on the untracked scratch buffer via a fence.
                        END_BLIT
                        BLIT
                        [blit copyFromBuffer:ds_buf sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bytes
                                  sourceSize:MTLSizeMake(w, h, 1)
                                   toTexture:dt destinationSlice:ds destinationLevel:dl
                           destinationOrigin:MTLOriginMake(0, 0, 0) options:bopt];
                    }
                }
                break;
            }
            case K_AMBIENT: {
                if (len != 10) { ok = 0; break; }
                __unsafe_unretained id<MTLComputePipelineState> ap = ambient_pipeline(o[0]);
                if (!ap || !ambient_cells || !ambient_points || !o[4] || !o[5] || !o[6]) break;
                st_amb++;
                static const MTLSize tgs[7] = {
                    {8, 4, 1}, {256, 1, 1}, {8, 4, 1}, {8, 4, 1}, {8, 8, 1}, {8, 8, 2}, {8, 8, 1}
                };
                COMPUTE
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:ap];
                RESET_COMPUTE_CACHE();
                [compute setBuffer:ambient_cells offset:0 atIndex:0];
                [compute setBuffer:ambient_points offset:0 atIndex:1];
                [compute setBytes:(const void *)(uintptr_t)o[7] length:o[8] atIndex:2];
                if (o[1]) [compute setTexture:OBJ(o[1]) atIndex:0];
                if (o[2]) [compute setTexture:OBJ(o[2]) atIndex:1];
                if (o[3]) [compute setTexture:OBJ(o[3]) atIndex:2];
                [compute dispatchThreadgroups:MTLSizeMake(o[4], o[5], o[6])
                        threadsPerThreadgroup:tgs[o[0]]];
                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                compute_dirty = 0;
                break;
            }
            case K_CLEAR_UAV: {
                if (len != 8) { ok = 0; break; }
                u64 mode = o[0];
                __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(mode);
                if (!cp || !o[1]) break;
                st_cuav++;
                struct clear_uav_args ca = {
                    .v = { (uint32_t)o[5], (uint32_t)(o[5] >> 32), (uint32_t)o[6], (uint32_t)(o[6] >> 32) },
                    .x0 = (uint32_t)o[2],
                    .y0 = (uint32_t)(o[2] >> 32),
                    .w = (uint32_t)o[3],
                    .h = (uint32_t)(o[3] >> 32),
                    .slices = (uint32_t)o[4],
                    .channels = (uint32_t)(o[3] >> 32),
                    .z0 = (uint32_t)(o[4] >> 32),
                    ._pad = 0,
                };
                if (mode == 0) {
                    if (!ca.w) break;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setBuffer:OBJ(o[1]) offset:o[2] atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    // From macbox-gdk: a barrier after the clear too. The clear leaves no current pipeline,
                    // so `=pipeline` puts none before the next dispatch, which could overlap the clear.
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    compute_dirty = 0;
                } else if (mode <= 10) {
                    if (!ca.w || !ca.h) break;
                    u64 z = (mode >= 4) ? (ca.slices ? ca.slices : 1) : 1;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:0];
                    if (mode <= 3) {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    } else {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, z)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    }
                    // From macbox-gdk: a barrier after the clear too. The clear leaves no current pipeline,
                    // so `=pipeline` puts none before the next dispatch, which could overlap the clear.
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    compute_dirty = 0;
                }
                break;
            }
            case K_EXPAND_RECTS_INDIRECT: {
                if (len < 9 || !render) { ok = 0; break; }
                if (rect_scratch && rect_offs && rect_seen < rect_expands) {
                    [render setVertexBuffer:rect_scratch
                                     offset:rect_offs[rect_seen++]
                            attributeStride:(o[3] & 0xffffffffu)
                                    atIndex:6 + (o[0] & 0xffffffffu)];
                    rect_expanded_next = 1;
                }
                break;
            }
            default:
                ok = 0;
            }
            if (!ok) break;
            at += len;
        }
        END_COMPUTE
        END_BLIT
        END_RENDER
        free(clamped_at);
        free(rect_offs);
#undef RESET_COMPUTE_CACHE
#undef RESET_RENDER_CACHE
#undef END_COMPUTE
#undef END_BLIT
#undef END_RENDER
#undef COMPUTE
#undef BLIT
        if (!ok) {
            a->bad = at;
            pthread_mutex_unlock(&submit_lock);
            return 0;
        }
        u64 st_rcom_ns = 0;
        os_unfair_lock_lock(&residency_lock);
        if (residency_added) {
            u64 r0 = st_on ? now_ns() : 0;
            [residency commit];
            if (st_on) st_rcom_ns = now_ns() - r0;
            residency_added = 0;
            residency_removed = 0;
            st_rcom++;
        }
        os_unfair_lock_unlock(&residency_lock);
        if (st_on) {
            gstats.cbs++;
            gstats.words += a->words;
            gstats.tlab_bytes += tlab_used;
            gstats.compute_enc += st_cenc;
            gstats.render_enc += st_renc;
            gstats.blit_enc += st_benc;
            gstats.dispatches += st_disp;
            gstats.draws += st_draw;
            gstats.mesh_draws += st_mesh;
            gstats.ind_c_batches += st_icb;
            gstats.ind_c_calls += st_icc;
            gstats.ind_r_batches += st_irb;
            gstats.ind_r_calls += st_irc;
            gstats.barriers_c += st_bc;
            gstats.barriers_r += st_br;
            gstats.ambient += st_amb;
            gstats.sync_depth += st_sdepth;
            gstats.clear_uav += st_cuav;
            gstats.res_commits += st_rcom;
            gstats.res_commit_ns += st_rcom_ns;
            gstats.resumed += st_resumed; gstats.empty_passes += st_empty; gstats.small_compute += st_small;
        }
        u64 serial = ++last_serial;
        if (scratch_slot >= 0) scratch_serial[scratch_slot] = serial;
        if (tlab_slot >= 0) tlab_serial[tlab_slot] = serial;
        if (rect_slot >= 0) rect_ring_serial[rect_slot] = serial;
        if (depth_slot >= 0) depth_ring_serial[depth_slot] = serial;
        [commands encodeSignalEvent:event value:serial];
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            // Keep pooled scratch, TLAB, rect-expand, and depth-sync buffers alive until the GPU finishes.
            (void)scratch;
            (void)tlab;
            (void)rect_scratch;
            (void)depth_scratch;
            if (done.status == MTLCommandBufferStatusError && error_word) {
                atomic_fetch_add(error_word, 1);
                report_error(done, serial);
            }
            if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0)
                atomic_fetch_add(gpu_word, (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9));
            if (pt_buffer) {
                NSData *data = pt_used && done.status == MTLCommandBufferStatusCompleted ? [pt_buffer resolveCounterRange:NSMakeRange(0, pt_used)] : nil;
                const MTLCounterResultTimestamp *t = data.bytes;
                if (t && data.length >= pt_used * sizeof(*t)) {
                    struct pass_times add = {0};
                    u64 first = 0, last = 0;
                    for (u64 i = 0; i < pt_used / 2; i++) {
                        u64 from = t[2 * i].timestamp, to = t[2 * i + 1].timestamp;
                        if (from == MTLCounterErrorValue || to == MTLCounterErrorValue || to < from) continue;
                        int k = pt_kind[i];
                        if (k == 9) continue;
                        add.n[k]++; add.ns[k] += (double)(to - from);
                        if (k == 1) {
                            u64 vend = t[2 * i + 2].timestamp, fstart = t[2 * i + 3].timestamp;
                            int split = pt_kind[i + 1] == 9 && vend != MTLCounterErrorValue && fstart != MTLCounterErrorValue && vend >= from && to >= fstart;
                            os_unfair_lock_lock(&ptimes_lock);
                            rp_kind_add(pt_key[i], pt_count[i], (double)(to - from), split ? (double)(vend - from) : 0, split ? (double)(to - fstart) : 0);
                            os_unfair_lock_unlock(&ptimes_lock);
                        }
                        if (k == 0 && pt_count[i] <= 2) { add.n[3]++; add.ns[3] += (double)(to - from); }
                        if (k == 0 && pt_pipe && pt_pipe[i]) {
                            os_unfair_lock_lock(&ptimes_lock);
                            pipe_time_add(pt_pipe[i], (double)(to - from));
                            os_unfair_lock_unlock(&ptimes_lock);
                        }
                        if (k == 1 && pt_count[i] == 0) { add.n[4]++; add.ns[4] += (double)(to - from); }
                        if (!first) first = from;
                        if (last && from > last) add.gaps += (double)(from - last);
                        if (to > last) last = to;
                    }
                    if (first && last > first) {
                        os_unfair_lock_lock(&ptimes_lock);
                        ptimes.cbs++;
                        atomic_fetch_add(&ptimes_cbs_total, 1);
                        ptimes.span += (double)(last - first);
                        ptimes.cb_gpu += (done.GPUEndTime - done.GPUStartTime) * 1e9;
                        ptimes.gaps += add.gaps;
                        for (int k = 0; k < 5; k++) { ptimes.n[k] += add.n[k]; ptimes.ns[k] += add.ns[k]; }
                        os_unfair_lock_unlock(&ptimes_lock);
                    }
                }
                free(pt_kind);
                free(pt_count);
                free(pt_key);
                free(pt_pipe);
            }
            if (!completion_word) return;
            u64 seen = atomic_load(completion_word);
            while (seen < serial && !atomic_compare_exchange_weak(completion_word, &seen, serial)) {}
        }];
        [commands commit];
        pthread_mutex_unlock(&submit_lock);
        a->serial = serial;
        a->ok = 1;
    }
    return 0;
}

// 8: waits until the GPU has finished serial `serial` or `timeout_ms` passed;
// `done` is the last serial finished.
struct wait_args { u64 serial, timeout_ms, done; };
static NTSTATUS wait_serial(void *p)
{
    struct wait_args *a = p;
    @autoreleasepool {
        [event waitUntilSignaledValue:a->serial timeoutMS:a->timeout_ms];
        a->done = event.signaledValue;
    }
    return 0;
}

// Private texture heap pools: separate long-lived render/depth targets (64 MiB
// heaps) from streamed CPU-fed textures (32 MiB heaps) so transient loading
// textures never pin render-target heaps and empty heaps reclaim cleanly.
static NSMutableArray<id<MTLHeap>> *tex_heaps;
static NSMutableArray<id<MTLHeap>> *rt_heaps;
static NSMutableArray<id<MTLHeap>> *buf_heaps;
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock buf_heap_lock = OS_UNFAIR_LOCK_INIT;
static const NSUInteger RT_HEAP_BYTES = 64ull << 20;
static const NSUInteger TEX_HEAP_MAX_ALLOC = 64ull << 20;

// The size of the streamed textures' heaps: 64 MiB as before, or
// `METAL_TEX_HEAP_MIB=<16..256>`. macbox f1bae746 makes them 32 MiB: a smaller heap
// is empty, and given back, sooner once the textures in it go. Asked under `tex_heap_lock`.
static NSUInteger tex_heap_bytes(void)
{
    static NSUInteger bytes;
    if (!bytes) {
        const char *v = getenv("METAL_TEX_HEAP_MIB");
        long mib = v ? atol(v) : 0;
        bytes = (mib >= 16 && mib <= 256) ? ((NSUInteger)mib << 20) : (64ull << 20);
        if (v && v[0])
            fprintf(stderr, "gdkrt_metal: METAL_TEX_HEAP_MIB: heaps of %lu MiB for streamed textures\n",
                    (unsigned long)(bytes >> 20));
    }
    return bytes;
}

static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep, _Atomic u64 *cnt_p, _Atomic u64 *bytes_p)
{
    if (!pool || pool.count <= keep) return;
    for (NSInteger k = (NSInteger)pool.count - 1; k >= 0 && pool.count > keep; k--) {
        id<MTLHeap> eh = pool[(NSUInteger)k];
        if (eh.usedSize == 0) {
            u64 sz = (u64)eh.allocatedSize;
            atomic_fetch_sub(cnt_p, 1);
            atomic_fetch_sub(bytes_p, sz);
            os_unfair_lock_lock(&residency_lock);
            [residency removeAllocation:eh];
            residency_removed++;
            os_unfair_lock_unlock(&residency_lock);
            [pool removeObjectAtIndex:(NSUInteger)k];
        }
    }
}

static void prune_empty_tex_heaps(void)
{
    os_unfair_lock_lock(&tex_heap_lock);
    prune_heap_pool_locked(tex_heaps, 2, &res_th_cnt, &res_th_bytes);
    prune_heap_pool_locked(rt_heaps, 1, &res_rh_cnt, &res_rh_bytes);
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    prune_heap_pool_locked(buf_heaps, 1, &res_bh_cnt, &res_bh_bytes);
    os_unfair_lock_unlock(&buf_heap_lock);
}

static id<MTLTexture> alloc_private_texture(MTLTextureDescriptor *d)
{
    MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
    if (sa.size == 0 || sa.size > TEX_HEAP_MAX_ALLOC) return nil;
    int is_rt = (d.usage & MTLTextureUsageRenderTarget) != 0;
    os_unfair_lock_lock(&tex_heap_lock);
    if (!tex_heaps) tex_heaps = [NSMutableArray new];
    if (!rt_heaps) rt_heaps = [NSMutableArray new];
    NSMutableArray<id<MTLHeap>> *pool = is_rt ? rt_heaps : tex_heaps;
    NSUInteger heap_bytes = is_rt ? RT_HEAP_BYTES : tex_heap_bytes();
    id<MTLTexture> t = nil;
    NSUInteger count = pool.count;
    // First-fit from oldest heap so long-lived textures pack into early heaps
    // and newer heaps empty out cleanly after loading bursts.
    for (NSUInteger k = 0; k < count; k++) {
        id<MTLHeap> h = pool[k];
        if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
            t = [h newTextureWithDescriptor:d];
            if (t) break;
        }
    }
    if (!t) {
        prune_heap_pool_locked(pool, is_rt ? 1 : 2, is_rt ? &res_rh_cnt : &res_th_cnt, is_rt ? &res_rh_bytes : &res_th_bytes);
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypeAutomatic;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = sa.size > heap_bytes ? sa.size : heap_bytes;
        id<MTLHeap> h = [device newHeapWithDescriptor:hd];
        if (h) {
            make_resident(h);
            if (is_rt) {
                atomic_fetch_add(&res_rh_cnt, 1);
                atomic_fetch_add(&res_rh_bytes, (u64)h.allocatedSize);
            } else {
                atomic_fetch_add(&res_th_cnt, 1);
                atomic_fetch_add(&res_th_bytes, (u64)h.allocatedSize);
            }
            [pool addObject:h];
            t = [h newTextureWithDescriptor:d];
        }
    }
    os_unfair_lock_unlock(&tex_heap_lock);
    return t;
}

// 9: a texture, made resident. `usage` and `storage` are MTLTextureUsage and
// MTLStorageMode values; `resource_id` is its gpuResourceID for heap entries.
struct texture_args { u64 type, format, width, height, depth, layers, levels, samples, usage, storage, ok, handle, resource_id; };

static NTSTATUS make_texture(void *p)
{
    struct texture_args *a = p;
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        d.usage = (MTLTextureUsage)a->usage;
        d.storageMode = (MTLStorageMode)a->storage;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = nil;
        int pooled = 0;
        if (a->storage == MTLStorageModePrivate) {
            t = alloc_private_texture(d);
            pooled = (t != nil);
        }
        if (!t) t = [device newTextureWithDescriptor:d];
        if (!t) return 0;
        if (!pooled) {
            make_resident(t);
            atomic_fetch_add(&res_stex_cnt, 1);
            atomic_fetch_add(&res_stex_bytes, (u64)t.allocatedSize);
        }
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 10: a sampler that heaps can hold. Filters, address modes and the compare
// function are MTLSampler* values; LOD clamps are float bits.
struct sampler_args { u64 min, mag, mip, u, v, w, compare, anisotropy, lod_min, lod_max, border, normalized, ok, handle, resource_id; };
static NTSTATUS make_sampler(void *p)
{
    struct sampler_args *a = p;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)a->min;
        d.magFilter = (MTLSamplerMinMagFilter)a->mag;
        d.mipFilter = (MTLSamplerMipFilter)a->mip;
        d.sAddressMode = (MTLSamplerAddressMode)a->u;
        d.tAddressMode = (MTLSamplerAddressMode)a->v;
        d.rAddressMode = (MTLSamplerAddressMode)a->w;
        d.compareFunction = (MTLCompareFunction)a->compare;
        d.maxAnisotropy = a->anisotropy ? a->anisotropy : 1;
        float lod_min, lod_max;
        uint32_t bits = (uint32_t)a->lod_min;
        memcpy(&lod_min, &bits, 4);
        bits = (uint32_t)a->lod_max;
        memcpy(&lod_max, &bits, 4);
        d.lodMinClamp = lod_min;
        d.lodMaxClamp = lod_max;
        d.borderColor = (MTLSamplerBorderColor)a->border;
        d.normalizedCoordinates = a->normalized != 0;
        d.supportArgumentBuffers = YES;
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:d];
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// 11: copies bytes between PE memory and a region of a shared texture on the
// CPU: `write` 1 uploads from `memory`, 0 reads into it. For tests and shots;
// the GPU must not be using the texture.
struct region_args { u64 texture, write, level, slice, x, y, z, width, height, depth, memory, row_bytes, image_bytes, ok; };
static NTSTATUS texture_region(void *p)
{
    struct region_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLRegion r = MTLRegionMake3D(a->x, a->y, a->z, a->width, a->height, a->depth ? a->depth : 1);
        if (a->write)
            [t replaceRegion:r mipmapLevel:a->level slice:a->slice withBytes:(const void *)(uintptr_t)a->memory
                 bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes];
        else
            [t getBytes:(void *)(uintptr_t)a->memory bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes
                fromRegion:r mipmapLevel:a->level slice:a->slice];
        a->ok = 1;
    }
    return 0;
}

// 14: a view of a texture in another format, type, range of levels and
// slices, or channel order (`swizzle`: MTLTextureSwizzle red, green, blue,
// alpha in bytes 0-3; 0 keeps the identity).
struct view_args { u64 texture, format, type, level, levels, slice, slices, swizzle, ok, handle, resource_id; };
static NTSTATUS make_view(void *p)
{
    struct view_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLTextureSwizzleChannels s = MTLTextureSwizzleChannelsDefault;
        if (a->swizzle)
            s = MTLTextureSwizzleChannelsMake(a->swizzle & 0xff, a->swizzle >> 8 & 0xff, a->swizzle >> 16 & 0xff, a->swizzle >> 24 & 0xff);
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                                     levels:NSMakeRange(a->level, a->levels)
                                                     slices:NSMakeRange(a->slice, a->slices)
                                                    swizzle:s];
        if (!v) return 0;
        a->resource_id = v.gpuResourceID._impl;
        a->handle = hand_out(v);
        a->ok = 1;
    }
    return 0;
}

// 15: a typed buffer view: a texture buffer of `width` texels of `format`
// over `buffer` from byte `offset` (16-byte aligned), read and written by
// shaders. The converter takes a typed view's heap entry as {address,
// the texture buffer's resource id, length}; it applies no element offset
// of its own, so the view starts where the title's does.
struct buffer_view_args { u64 buffer, offset, width, format, bytes_per_texel, ok, handle, resource_id; };
static NTSTATUS make_buffer_view(void *p)
{
    struct buffer_view_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        switch (a->format) {
        // Non-writable Metal pixel formats (A8, sRGB, packed 16-bit, RGB9E5):
        // requesting ShaderWrite makes newTextureWithDescriptor return nil.
        case 1: case 11: case 31: case 40: case 41: case 42: case 43: case 71: case 81: case 93:
            usage = MTLTextureUsageShaderRead;
            break;
        default:
            break;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:(MTLPixelFormat)a->format
                                                                                         width:a->width
                                                                               resourceOptions:b.resourceOptions
                                                                                         usage:usage];
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        if (!t && (usage & MTLTextureUsageShaderWrite)) {
            d.usage = MTLTextureUsageShaderRead;
            t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        }
        if (!t) return 0;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// Shared buffer heap pool for PhysicalHeap sections <= 32 MiB (64 KiB aligned),
// keeping the residency set small even when the title allocates many small
// physical-page sections.
static const NSUInteger BUF_HEAP_BYTES = 256ull << 20;
static const NSUInteger BUF_HEAP_MAX_ALLOC = 32ull << 20;

// 16: allocates a shared, untracked Metal buffer of `len` bytes (zeroed) for
// backing a physical-page section, made resident (directly or via its heap).
struct new_buffer_args { u64 len, ok, handle, gpu, cpu; };
static NTSTATUS make_buffer(void *p)
{
    struct new_buffer_args *a = p;
    @autoreleasepool {
        if (a->len == 0) return 0;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = nil;
        int pooled = 0;
        // Suballocate 64 KiB-multiple sections up to 32 MiB from 256 MiB shared
        // heaps; verify 16 KiB page alignment required by mach_vm_remap.
        if (a->len <= BUF_HEAP_MAX_ALLOC && (a->len & 0xffffull) == 0) {
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:a->len options:opts];
            if (sa.size > 0 && sa.size <= BUF_HEAP_BYTES) {
                os_unfair_lock_lock(&buf_heap_lock);
                if (!buf_heaps) buf_heaps = [NSMutableArray new];
                NSUInteger count = buf_heaps.count;
                for (NSUInteger k = 0; k < count; k++) {
                    id<MTLHeap> h = buf_heaps[k];
                    if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                            break;
                        }
                    }
                }
                if (!b) {
                    prune_heap_pool_locked(buf_heaps, 1, &res_bh_cnt, &res_bh_bytes);
                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                    hd.type = MTLHeapTypeAutomatic;
                    hd.storageMode = MTLStorageModeShared;
                    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    hd.size = BUF_HEAP_BYTES;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        make_resident(h);
                        atomic_fetch_add(&res_bh_cnt, 1);
                        atomic_fetch_add(&res_bh_bytes, (u64)h.allocatedSize);
                        [buf_heaps addObject:h];
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                        }
                    }
                }
                os_unfair_lock_unlock(&buf_heap_lock);
            }
        }
        if (pooled) {
            // Reused heap regions are not guaranteed zeroed by Metal.
            memset(b.contents, 0, a->len);
        } else {
            b = [device newBufferWithLength:a->len options:opts];
            if (!b) return 0;
            make_resident(b);
            atomic_fetch_add(&res_sbuf_cnt, 1);
            atomic_fetch_add(&res_sbuf_bytes, (u64)b.allocatedSize);
        }
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->cpu = (u64)(uintptr_t)b.contents;
        a->ok = 1;
    }
    return 0;
}

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    init,
    nop,
    make_layer,
    present,
    wrap,
    release_handle,
    make_pipeline,
    submit,
    wait_serial,
    make_texture,
    make_sampler,
    texture_region,
    make_graphics,
    make_depth,
    make_view,
    make_buffer_view,
    make_buffer,
};
OBJC
codesign -s - -f "$so_tmp" 2>/dev/null

"$cc" -O2 -shared -o "$dll_tmp" -x c - <<'C'
/* The PE side of the Metal bridge: nothing but a module for Wine to bind
   gdkrt_metal.so to. gdkrt finds the library's calls through ntdll. */
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)instance; (void)reason; (void)reserved;
    return TRUE;
}
C
# Wine treats a PE file as builtin when "Wine builtin DLL" and a NUL are at
# offset 0x40 (server/mapping.c). That is in the DOS stub, before the PE
# header (its offset is the 32-bit word at 0x3c), which must start at 0x60
# or later for the 32 bytes to fit.
pe=$(od -An -t u4 -j 60 -N 4 "$dll_tmp" | tr -d ' ')
[ "$pe" -ge 96 ] || { echo "$dll: PE header at $pe, inside the builtin mark" >&2; exit 1; }
{ printf 'Wine builtin DLL'; head -c 16 /dev/zero; } | dd of="$dll_tmp" bs=1 seek=64 conv=notrunc 2>/dev/null
nm -gU "$so_tmp" | grep -q ___wine_unix_call_funcs || { echo "$so: no __wine_unix_call_funcs" >&2; exit 1; }
mv -f "$so_tmp" "$so"
mv -f "$dll_tmp" "$dll"
rmdir "$dll_dir_tmp" 2>/dev/null || true
rm -rf "$so_tmp.dSYM"
