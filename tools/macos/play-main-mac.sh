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
d GUARD_LOOKUP 1;          d AMBIENT estimate
d MAPDATA_BUDGET 40;       d COPY_ORDER split
d BATCH_CLAMPS 1;          d UAV_SIZE_LEVEL0 07f451a14b13fecb
d TEXTURE_BACK 256x256f41,256x256f16,64x64f16,128x128f36
d HEAP_LOCKS 1;            d HEAP_SYNC_THREADS 4
d ASYNC_SUBMIT 1;          d ASYNC_PREWARM 1
d ASYNC_HEAP_SYNC 1;       d ASYNC_SIGNALS 1
d ASYNC_SETTLE_ALL 1;      d ALIAS_BUFFERS 1
d CENSUS_FAST 1;           d CENSUS_BATCH 1
d SHADER_OPT 64;           d AMBIENT_FLOOR 0.1
d PLACED_TWIN 1;           d AMBIENT_REFLECT_FLOOR 0.15
d SKIP_PIPELINES '';      d HALVES_WHOLE_WAVE 1
d ALPHA_LIGHT 0;          d RAY_SKIP activate,shadow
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
# Series S profile (--console series-s): show the world's plane, with the subtitles drawn over it.
case " $* " in *series-s*) d PRESENT_PLANE 0; d PRESENT_COMPOSITE 1;; esac
# Faster, lower resolution: OUTPUT=1920x1080
# Slow state (README "Optional: the wire limit"): raising the limit needs root, so only a hint,
# and only on Macs with 48 GB or more (the only size measured).
[ "$(sysctl -n hw.memsize 2>/dev/null || echo 0)" -lt 51539607552 ] ||
  [ "$(sysctl -n vm.global_user_wire_limit 2>/dev/null || echo 0)" -ge 68719476736 ] ||
  echo "play-main-mac.sh: runs may slow down partway; see README \"Optional: the wire limit\" (needs sudo)" >&2
exec "$(dirname "$0")/gdkrt.sh" run --execute "$exe" "$@"
