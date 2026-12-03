# gdkrt

**Run Xbox Series (GDK) games you own on Apple Silicon Macs.**

gdkrt loads a game's Xbox Series executable under CrossOver Wine and Rosetta 2, stands in for the console's system libraries, and draws the picture with a native Metal backend.

[![CI](https://github.com/64bitMango/gdkrt-macos/actions/workflows/ci.yml/badge.svg)](https://github.com/64bitMango/gdkrt-macos/actions/workflows/ci.yml)
&nbsp;Inspired by the work of [0xjohnny](https://github.com/0xjohnnydev).

> [!IMPORTANT]
> Source code only. This repository contains no game files, keys or console software. You need your own copy of the game.

**Contents:** [At a glance](#at-a-glance) · [Install](#install) · [Play](#play) · [Controls](#controls) · [Settings](#settings) · [How it works](#how-it-works) · [Performance](#performance) · [Known issues](#known-issues) · [Troubleshooting](#troubleshooting) · [Development](#development)

## At a glance

| | |
|---|---|
| **Mac** | Apple Silicon, macOS 15 or newer. Runs from 16 GB; 48 GB or more for steady frame rates |
| **Speed** | 24–30 fps on an M5 Pro (Series S profile, 1280×720) |
| **Picture** | The game's own ray-traced lighting, reflections and see-through glass |
| **Input** | Xbox and PlayStation controllers, or keyboard and mouse |
| **Disk** | About 15 GB for the build, plus the game |

## Install

1. **Get the code.**
   ```bash
   git clone https://github.com/64bitMango/gdkrt-macos.git
   cd gdkrt-macos
   ```
2. **Download Apple's Game Porting Toolkit** (4.0 beta 3 or newer) from [Apple's developer downloads](https://developer.apple.com/download/all/?q=game%20porting%20toolkit). A free Apple account works. Leave the `.dmg` in Downloads, unopened.
3. **Build everything.** The first run takes about an hour and needs [Homebrew](https://brew.sh). If it stops, fix what it reports and run it again.
   ```bash
   ./setup.sh
   ```
4. **Build the Metal bridge** (a few seconds):
   ```bash
   sh tools/macos/metal-bridge.sh target/metal x86_64-w64-mingw32-gcc
   ```
5. **Point gdkrt at your game.** Copy `gdkrt.example.toml` to `gdkrt.toml` and set `game_dir` to the game's folder. Keep the folder exactly as the game ships it; don't flatten or symlink it.

## Play

```bash
GAME_EXE=<the game's executable file name> tools/macos/play-metal.sh
```

or give the full path: `tools/macos/play-metal.sh <path to the executable>`.

- The launcher applies the measured [defaults](#settings) and uses the Series S profile (`--console series-s`) unless you pass `--console series-x`.
- The first launch compiles and caches shaders, so it stutters for a while. Later launches start warm.
- `RUN_LOG=<file>` writes the log to a file. Keep logs outside the repository.
- An FPS counter shows at the top left; `METAL_FPS_OVERLAY=0` hides it.

## Controls

Xbox and PlayStation controllers work over USB or Bluetooth once paired with macOS; see [docs/macos.md](docs/macos.md#controls) for PlayStation controllers. With no controller connected, the keyboard and mouse drive a stand-in controller while the game's window has focus.

| Setting | Default | Effect |
|---|---|---|
| `STICK_DEADZONE` | `0.15` | Stick dead zone |
| `PAD_RUMBLE` | `0` | Rumble off; `1` to try it |
| `PAD_REARM` | `1` | Restarts a controller that stops responding |
| `MOUSE_LOOK` | `1` | The mouse moves the right stick; a number sets the sensitivity, `0` turns it off |

## Settings

Every setting is an environment variable with no prefix. The launchers set measured defaults, and a value you set yourself always wins:

```bash
BVH_BUILDER=0 METAL_STATS=1 tools/macos/play-metal.sh
```

```mermaid
flowchart LR
    you["Your environment variables"] --> metal["play-metal.sh<br/>Metal backend, CPU translation,<br/>mouse look"]
    metal --> main["play-main-mac.sh<br/>lighting, shaders, memory,<br/>input"]
    main --> run["gdkrt.exe under Wine"]
    you -. "your values win" .-> main
```

### Most useful

| Variable | Default | What it does |
|---|---|---|
| `BVH_BUILDER` | `1` | The game's own ray tracing: bounce light in shade, see-through glass. `0` is about 1 fps faster with flatter light |
| `FRAME_GEN` | off | `1` shows a MetalFX-generated frame between the game's frames (macOS 26 or later; unfinished) |
| `METAL_FPS_OVERLAY` | on | `0` hides the FPS counter |
| `METAL_STATS` | off | `1` logs GPU and CPU time per frame |
| `RENDER_SCALE` | game's own | `0.5` is faster and softer |
| `OUTPUT` | game's own | `1920x1080` lowers the output resolution |
| `GAME_EXE`, `RUN_LOG` | — | The executable's file name; a file for the log |

<details>
<summary><b>All launcher defaults</b></summary>

**Metal backend and CPU** (`play-metal.sh`)

| Variable | Default |
|---|---|
| `GPU` | `metal` |
| `METAL_DLL`, `MSC_LIB` | the bridge stub and Apple's `libmetalirconverter`, under `target/` |
| `NATIVE_CLEAR_LOOPS`, `NATIVE_SSE4A` | `1`, `1` (CPU instructions Rosetta lacks, translated at load) |
| `WINEMSYNC` | `1` |
| `LIMIT_EXITS`, `RELAX_FLOAT`, `INDIRECT_UNFILLED` | `1`, `safe`, `1` |

**Lighting and picture**

| Variable | Default |
|---|---|
| `BVH_BUILDER`, `UAV_SIZE_LEVEL0` | `1`, `1` |
| `EXPOSURE_REALTIME`, `TIME_STEP_MAX` | `1`, `0.25` (exposure recovers from cuts in about 2 s) |
| `PLACED_TWIN`, `PLACED_AT_ONCE` | `1`, `keep` (reflections; no black flashes on moved textures) |
| `DESCRIPTOR_AS_DATA` | `1` (water simulation) |
| `NO_DEPTH_WRITE` | `edc1cad8ffb79bc9` (no blur band along letterbox bars) |
| `AMBIENT_FLOOR`, `AMBIENT_REFLECT_FLOOR`, `AMBIENT_SKY` | `0.1`, `0.15`, `0.36,0.01,0.4` (used only with `AMBIENT=estimate`) |
| `TEXTURE_BACK` | `256x256f41,256x256f16,64x64f16,128x128f36` |
| `PRESENT_PLANE`, `PRESENT_COMPOSITE` | `0`, `1` with the Series S profile |

**Shaders and GPU work**

| Variable | Default |
|---|---|
| `HALVES_LOCAL`, `HALVES_SHARED_LDS`, `HALVES_EXCHANGE`, `HALVES_WALK`, `HALVES_LDS_ROUNDS`, `HALVES_WHOLE_WAVE` | `1` each (console 64-lane waves on Apple's 32-lane SIMD groups) |
| `HALVES_WHOLE_WAVE_LDS` | seven shader hashes, see `tools/macos/play-main-mac.sh` |
| `SHADER_OPT`, `QUAD_SWAP`, `METAL_BC_CASTS` | `64`, `1`, `1` |
| `METAL_SERIAL_COMPUTE` | `pipeline` |
| `BATCH_CLAMPS`, `MESH_FIRST_COUNT`, `SKIP_PIPELINES` | `1`, `1`, empty |

**Memory, streaming and threads**

| Variable | Default |
|---|---|
| `PATCH_MASKED`, `FAULT_TRACKING`, `GUARD_LOOKUP`, `NULL_PAGE` | `all`, `1`, `1`, `1` |
| `VETTED_PAGES`, `WATCH_RUNS`, `OPENED_FAULTS` | `1`, `1`, `1` |
| `ALIAS_BUFFERS`, `COPY_ORDER`, `NMT_COPIES`, `VIEW_INLINE` | `1`, `split`, `locks`, `all` |
| `HEAP_LOCKS`, `HEAP_SYNC_THREADS`, `HEAP_SYNC_FAST` | `1`, `4`, `1` |
| `ASYNC_SUBMIT`, `ASYNC_PREWARM`, `ASYNC_HEAP_SYNC`, `ASYNC_SIGNALS`, `ASYNC_SETTLE_ALL` | `1` each |
| `CENSUS_FAST`, `CENSUS_BATCH`, `SLOT_STEPS` | `1`, `1`, `batch` |
| `MAPDATA_BUDGET`, `DSTORAGE_ORDER` | `40`, `1` |
| `METAL_HOT_PEEK`, `METAL_QUIET_LIST`, `METAL_TAKE_MANY` | `3`, `1`, `1` |
| `WATCH_STRIPES`, `WATCH_BATCH`, `METAL_REFRESH_BATCH`, `METAL_TEXTURE_SHARDS`, `METAL_UPLOAD_WEIGHT` | `1` each |

**Input**

| Variable | Default |
|---|---|
| `KEYBOARD`, `KEYS` | `classic`, `20:Enter,30:Enter,40:Enter` (presses Enter on the first screens; `KEYS=` turns it off) |
| `INPUT_LATCH`, `INPUT_REFOCUS`, `INPUT_WATCH` | `1` each |
| `STICK_DEADZONE`, `PAD_REARM`, `PAD_RUMBLE` | `0.15`, `1`, `0` |

`CODE_TABLE_LOADS=1` stays off: in testing it turned the picture white at about 2 fps. To light the world without ray tracing: `BVH_BUILDER=0 AMBIENT=estimate ALPHA_LIGHT=0 RAY_SKIP=activate,shadow`. Every switch is described in [docs/macos.md](docs/macos.md).

</details>

## How it works

```mermaid
flowchart LR
    exe["Game executable<br/>(your own copy)"] --> loader
    subgraph wine["CrossOver Wine + Rosetta 2"]
        loader["gdkrt-loader<br/>maps and patches the image"] --> hle["gdkrt-hle<br/>console runtime: memory, files,<br/>input, audio, DirectStorage"]
        hle --> gpu["gdkrt-gpu<br/>graphics calls, descriptors,<br/>command lists"]
        gpu --> shader["gdkrt-shader<br/>console shaders to DXIL"]
    end
    shader --> irc["Apple libmetalirconverter<br/>DXIL to Metal"]
    gpu --> bridge["Metal bridge<br/>gdkrt_metal.so"]
    irc --> bridge
    bridge --> metal(["Metal on Apple Silicon"])
```

| Part | What it does |
|---|---|
| Loader (`crates/gdkrt-loader`) | Maps the Xbox Series executable into a Windows x64 process under Wine and translates CPU instructions Rosetta 2 lacks (`CLZERO`, SSE4a `insertq`) at load |
| Console runtime (`crates/gdkrt-hle`) | Stands in for the console's system libraries: memory and physical heaps, files and saves, DirectStorage, input, audio |
| GPU layer (`crates/gdkrt-gpu`) | Records the game's graphics work and replays it on Metal through a Wine unix-call bridge, with zero-copy memory shared with the GPU. A D3D12 path through D3DMetal remains when `GPU=metal` is not set |
| Shader compiler (`crates/gdkrt-shader`) | Recompiles the console's RDNA 2 shaders to DXIL, which Apple's `libmetalirconverter` turns into Metal |
| Formats (`crates/gdkrt-formats`) | Texture detiling and decompression, audio decoding |

## Performance

Measured with the native Metal backend and the launcher defaults, Series S profile at 1280×720.

| Mac | Scene | fps | GPU time per frame |
|---|---|---|---|
| MacBook Pro M5 Pro, 48 GB | Menus and loading | 30 | 2–4 ms |
| MacBook Pro M5 Pro, 48 GB | A saved game at a house at sunset, ray tracing on | 24.6 | 40 ms |
| MacBook Pro M5 Pro, 48 GB | The same, ray tracing off (`BVH_BUILDER=0`) | 25.4 | 39 ms |
| MacBook Pro M5 Pro, 48 GB | The same, with `FRAME_GEN=1` | 23.5 (game frames) | 39 ms |
| MacBook Pro M5 Pro, 64 GB | Opening cutscenes and first mission, ray tracing off | 26–30 | 25–37 ms |

Tried it on another Mac? Open an issue with your Mac, memory, fps and the output of `METAL_STATS=1`.

## Known issues

- **Some runs slow to about 2 fps partway through.** macOS takes the game's GPU memory out of wired memory. See [Troubleshooting](#troubleshooting).
- **A rare crash** minutes into the world, about 1 run in 27: the game's own watchdog stops it.
- **Distant objects arrive late** after a camera cut (5 to 35 s); the game streams them per frame, so it takes longer at our frame rate.
- **The picture can stay white for 3 to 4 s** after some cuts while the exposure catches up.
- **Rooms seen through glass** can look darker than expected at dusk.
- **At 1920×1080 output** the game's interface is drawn twice too large.
- **Frame generation** (`FRAME_GEN=1`) is unfinished.

Recent changes are in [WHATS-NEW.md](WHATS-NEW.md).

## Troubleshooting

<details>
<summary><b>The frame rate drops to about 2 fps partway through a run</b></summary>

GPU submissions wait inside macOS while the GPU sits idle. macOS has run out of room under its system-wide limit on locked memory and keeps evicting the game's GPU memory. On Macs with 48 GB or more, raising the limit fixed it in testing (0 of 7 runs slow, against about 40% before). It needs your password and lasts until you restart the Mac:

```bash
sysctl vm.global_user_wire_limit                     # note the current value first
sudo sysctl vm.global_user_wire_limit=68719476736    # 64 GiB, only if the value is lower
```

Don't set it higher than 64 GiB. On Macs with less than 48 GB this is untested; leave it alone. To undo before a restart, set the value you noted.

To confirm the cause right after a slow run (type `/usr/bin/log` in full; in zsh plain `log` is a different command):

```bash
/usr/bin/log show --last 30m --predicate 'process == "kernel" AND eventMessage CONTAINS "FAILED To Free"' | grep -c "FAILED To Free"
```

Above 0 means this was the cause.

</details>

<details>
<summary><b>The game slows down when its window is covered</b></summary>

macOS App Nap lowers the game's priority while its window is hidden. Turning App Nap off for all apps fixed it in testing:

```bash
defaults write -g NSAppSleepDisabled -bool YES     # off
defaults delete -g NSAppSleepDisabled              # undo
```

</details>

<details>
<summary><b>The controller does nothing</b></summary>

- Pair it with macOS first, then start the game.
- PlayStation controllers need one extra Wine setting; see [docs/macos.md](docs/macos.md#controls).
- On an older install, run `./setup.sh` again to add SDL2 support, then reconnect the controller.

</details>

<details>
<summary><b>The picture is white or washed out</b></summary>

- For a few seconds after a cut this is the exposure catching up; see [Known issues](#known-issues).
- If it stays white, check that `CODE_TABLE_LOADS` is not set.
- If the frame rate is also about 2 fps, see the first item above.

</details>

<details>
<summary><b>The first minutes stutter</b></summary>

Shaders compile and cache on the first launch. Later launches start warm. `METAL_NO_CACHE=1` bypasses the cache when you need to rule it out.

</details>

## Development

```bash
cargo test --workspace          # host unit tests
cargo xtask policy              # asset policy: nothing from a game may be committed
tools/macos/test-wine.sh        # GPU tests under Wine
```

- [DEVELOPING.md](DEVELOPING.md): how changes are made and measured
- [CONTRIBUTING.md](CONTRIBUTING.md): pull requests
- [docs/macos.md](docs/macos.md): every Mac problem, fix and switch in detail
- [docs/architecture.md](docs/architecture.md): crate layout and data flow
- [AGENTS.md](AGENTS.md): notes for AI coding tools

New behaviour goes behind an environment switch, off until measured, one fix per commit.

## Credits and licence

Inspired by the work of [0xjohnny](https://github.com/0xjohnnydev). Every contributor's commits are kept in this repository's history.

Licensed under GPL-3.0 ([LICENSE](LICENSE)). Not affiliated with or endorsed by any game publisher, Microsoft or Apple. All trademarks belong to their owners.
