#!/bin/sh
# Starts the game with the settings main-mac is measured with (see README.md).
# Usage: tools/macos/play-main-mac.sh <the game's executable> [more gdkrt arguments]
# Any switch you set yourself before running this wins over the defaults below.
[ -n "$1" ] || { echo "usage: $0 <the game's executable>" >&2; exit 2; }
exe="$1"; shift
d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
d PATCH_MASKED all;        d FAULT_TRACKING 1
d HALVES_LOCAL 1;          d HALVES_SHARED_LDS 1
d HALVES_EXCHANGE 1;       d HALVES_WALK 1
d GUARD_LOOKUP 1
# Ray tracing as macbox-gdk runs it (its tools/macos/run.sh defaults): the title's BVH builder
# runs, so its own ray-traced light (screen probes, alpha light for glass and fog, local light
# shadows) replaces our stand-ins (AMBIENT=estimate, ALPHA_LIGHT=0,
# RAY_SKIP=activate,shadow), and size queries on writable images ask for level 0 in
# every program, not only the shadow min/max one. On 2 December, from the same save (house
# deck at sunset): shade near the camera gets bounce light instead of near-black, and the
# sliding glass door shows the room behind it; 24.6 against 25.4 fps, GPU 40.2 against 38.6 ms.
# CODE_TABLE_LOADS=1 (also a macbox-gdk default) is left off: the picture went white
# and the game ran at 1.7 fps with it. The old stand-ins come back with BVH_BUILDER=0
# AMBIENT=estimate ALPHA_LIGHT=0 RAY_SKIP=activate,shadow.
d BVH_BUILDER 1;           d UAV_SIZE_LEVEL0 1
d MAPDATA_BUDGET 40;       d COPY_ORDER split
d BATCH_CLAMPS 1
d TEXTURE_BACK 256x256f41,256x256f16,64x64f16,128x128f36
d HEAP_LOCKS 1;            d HEAP_SYNC_THREADS 4
d ASYNC_SUBMIT 1;          d ASYNC_PREWARM 1
d ASYNC_HEAP_SYNC 1;       d ASYNC_SIGNALS 1
d ASYNC_SETTLE_ALL 1;      d ALIAS_BUFFERS 1
d CENSUS_FAST 1;           d CENSUS_BATCH 1
d SHADER_OPT 64;           d AMBIENT_FLOOR 0.1
d PLACED_TWIN 1;           d AMBIENT_REFLECT_FLOOR 0.15
d SKIP_PIPELINES '';      d HALVES_WHOLE_WAVE 1
d HALVES_WHOLE_WAVE_LDS 03e3e26783a5799b,fd8393c7f4e0e3da,7168dd781ca7efb9,d2b169b82f67ec5b,edb8e66237fc38e6,049459e0c78e0d50,11276d0c8bbe180a
d NULL_PAGE 1
d METAL_BC_CASTS 1
d NO_DEPTH_WRITE edc1cad8ffb79bc9
d DSTORAGE_ORDER 1
d AMBIENT_SKY 0.36,0.01,0.4
d HEAP_SYNC_FAST 1;       d EXPOSURE_REALTIME 1
d HALVES_LDS_ROUNDS 1;     d PLACED_AT_ONCE keep
d INPUT_LATCH 1;           d INPUT_REFOCUS 1
d INPUT_WATCH 1;           d STICK_DEADZONE 0.15
d TIME_STEP_MAX 0.25;     d DESCRIPTOR_AS_DATA 1
d PAD_REARM 1;            d PAD_RUMBLE 0
d SLOT_STEPS batch;       d QUAD_SWAP 1
d VETTED_PAGES 1;         d WATCH_RUNS 1
d VIEW_INLINE all
# Presses Enter on the first screens (20, 30 and 40 s in). Set KEYS= to turn it off.
d KEYS 20:Enter,30:Enter,40:Enter
# The keyboard as classic PC keys (docs/macos.md, Controls); the grave accent key
# swaps the on-foot and vehicle keys. KEYBOARD=0 gives the old keys back.
d KEYBOARD classic
# Native Metal backend only (GPU=metal): the bridge's own default is serial compute.
# METAL_SERIAL_COMPUTE=0 (dispatches of one pass may overlap unless the title put a
# barrier between them) was the default here for part of 1 December: 23.6 to 27.7 fps over the
# opening on a 48 GB M5 Pro, but the auto-exposure goes wrong with it: the picture is white for
# 20 s after the cuts at 65 s and 155 s of the opening and stays white from 316 s on, into play
# (frame dumps every 5 s; none of that with serial compute). Not to be turned on as it is.
# METAL_SERIAL_COMPUTE=pipeline (from macbox-gdk, its default) is the default here since
# 2 December: dispatches run in order except consecutive dispatches of one program, which may
# overlap (the title's batches of one program per object), and the title's tensor programs,
# which feed one dispatch into the next, stay in order. From the same save, outdoors: 40.2 and
# 40.4 ms of GPU time against 44.0 serial; indoors 37.4 to 37.7 against 40.4 to 40.8. Brightness
# over 240 s and the per-pixel flicker of dumped frames match serial. If a batch of particles,
# sprites or characters ever flickers, METAL_SERIAL_COMPUTE=1 gives serial back.
d METAL_SERIAL_COMPUTE pipeline
# Native Metal backend only: the once-a-frame texture refresh on the title's render thread.
# About 370 textures a frame are found written but unchanged (they share 64 KiB pages with a
# few textures the title rewrites every frame, Bink video among them). Such a texture is read
# and hashed without taking and guarding its pages again (METAL_HOT_PEEK=3: after 3
# such refreshes in a row; every change is still seen, since the pages are hashed each frame),
# settled textures are found by their trackers' dirty bit instead of a walk over all 32,000
# (METAL_QUIET_LIST), and the pages of all written textures are taken together
# (METAL_TAKE_MANY, from macbox-gdk). On 2 December, outdoors from the same save, two
# runs each: the refresh 3.3 and 3.4 ms a frame against 5.0 and 5.5, write faults 167 a frame
# against 224, guard lock waits 12 to 13 ms against 21. =0 turns each off.
d METAL_HOT_PEEK 3;       d METAL_QUIET_LIST 1
d METAL_TAKE_MANY 1
# Native Metal backend only: the write watch's locks, from macbox-gdk 60c3ac4cc and 68188b2ac.
# Page protection calls leave the one guard lock for 64 stripe locks of 4 MiB
# (WATCH_STRIPES), trackers and written pages are handled in batches
# (WATCH_BATCH, METAL_REFRESH_BATCH), the texture tables are in 64 shards
# (METAL_TEXTURE_SHARDS) and uploads are scheduled by written bytes
# (METAL_UPLOAD_WEIGHT); NMT_COPIES=locks and OPENED_FAULTS=1 are the
# shared read side those need (macbox-gdk's launcher sets both). On 2 December, from the same
# save: guard lock waits 5.6 to 6.0 ms a frame against 9.0 and 9.3 on a scripted walk, 7.4
# against 12.2 standing still, the part of it in write faults 0.5 against 1.2; nine runs
# without an error. A hang while the world streams would point here: =0 on
# WATCH_STRIPES gives the one lock back.
d NMT_COPIES locks;       d OPENED_FAULTS 1
d WATCH_STRIPES 1;        d WATCH_BATCH 1
d METAL_REFRESH_BATCH 1;  d METAL_TEXTURE_SHARDS 1
d METAL_UPLOAD_WEIGHT 1
# Native Metal backend only: an indirect mesh record runs its first count alone, as (x, 1, 1),
# as upstream (pragyaangaur 118f5594) and gdkrt-NVIDIA (216bca96) always do: the terrain's
# tessellation stores (n, 0, 0), which drew nothing and left the ground black. No cost over the
# opening on a 48 GB M5 Pro (1 December: 31.8 against 31.7 to 31.8 ms of GPU time a frame).
d MESH_FIRST_COUNT 1
# The render scale stays the title's own (2/3: 1280x720 for the Series S profile's 1920x1080
# picture). RENDER_SCALE=0.5 is faster and softer (29.4 against 27.7 fps over the opening,
# GPU time 33 to 25 ms a frame, 1 December); above 2/3 this profile stops at the title's assert.
# Series S profile (--console series-s): show the world's plane, with the subtitles drawn over it.
case " $* " in *series-s*) d PRESENT_PLANE 0; d PRESENT_COMPOSITE 1;; esac
# Faster, lower resolution: OUTPUT=1920x1080
# Slow state (README "Optional: the wire limit"): raising the limit needs root, so only a hint,
# and only on Macs with 48 GB or more (the only size measured).
[ "$(sysctl -n hw.memsize 2>/dev/null || echo 0)" -lt 51539607552 ] ||
  [ "$(sysctl -n vm.global_user_wire_limit 2>/dev/null || echo 0)" -ge 68719476736 ] ||
  echo "play-main-mac.sh: runs may slow down partway; see README \"Optional: the wire limit\" (needs sudo)" >&2
exec "$(dirname "$0")/gdkrt.sh" run --execute "$exe" "$@"
