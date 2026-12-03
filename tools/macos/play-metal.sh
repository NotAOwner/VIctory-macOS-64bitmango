#!/bin/sh
# Starts the game on the native Metal backend (GPU=metal) with the settings measured on
# 1 and 2 December (docs/macos.md: the native Metal backend's switches, Controls).
# Usage: tools/macos/play-metal.sh [the game's executable] [more gdkrt arguments]
# Without an executable it takes $GAME_EXE (the executable's file name) in gdkrt.toml's game_dir.
# Any switch you set yourself before running this wins over the defaults below.
# RUN_LOG=<file> also writes the run's log there (outside the repository).
cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"
exe="$1"
if [ -n "$exe" ]; then
    shift
else
    dir=$(sed -n "s/^game_dir *= *'\(.*\)' *$/\1/p" gdkrt.toml 2>/dev/null | head -n 1)
    [ -n "$dir" ] || { echo "usage: $0 <the game's executable> (or set game_dir in gdkrt.toml)" >&2; exit 2; }
    [ -n "${GAME_EXE:-}" ] || { echo "set GAME_EXE to the executable's file name, or pass its path" >&2; exit 2; }
    exe="$dir\\$GAME_EXE"
fi
[ -f "$ROOT/target/metal/x86_64-unix/gdkrt_metal.so" ] ||
    { echo "no Metal bridge: sh tools/macos/metal-bridge.sh target/metal <x86_64-w64-mingw32 compiler>" >&2; exit 1; }
d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
d GPU metal
d METAL_DLL "Z:$(printf %s "$ROOT" | tr '/' '\\')\\target\\metal\\x86_64-windows\\gdkrt_metal.dll"
d MSC_LIB "$ROOT/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
export WINEDLLPATH="$ROOT/target/metal${WINEDLLPATH:+:$WINEDLLPATH}"
d NATIVE_CLEAR_LOOPS 1;  d NATIVE_SSE4A 1
d WINEMSYNC 1
# From 64bitMango, measured with the switches above and kept in the same shader cache.
d LIMIT_EXITS 1;         d RELAX_FLOAT safe
d INDIRECT_UNFILLED 1
# The mouse turns the camera (docs/macos.md, Controls). MOUSE_LOOK=0 turns it off.
d MOUSE_LOOK 1
case " $* " in *--console*) ;; *) set -- "$@" --console series-s ;; esac
if [ -n "${RUN_LOG:-}" ]; then
    exec tools/macos/play-main-mac.sh "$exe" "$@" > "$RUN_LOG" 2>&1
fi
exec tools/macos/play-main-mac.sh "$exe" "$@"
