# gdkrt for Apple Silicon Macs — Native Metal

> **Fork notice:** gdkrt is a fork of the Halfwave macOS port by [halfwave50](https://github.com/halfwave50) (branched from `main-mac` at `a8aecd4`), with the native Metal backend by [0xjohnnydev](https://github.com/0xjohnnydev). Every contributor's commits are kept in this repository's history.
>
> **Switch names:** environment switches have no prefix. Older notes may show them with one; the names are otherwise the same (`METAL_STATS=1`, `BVH_BUILDER=1`).


This fork adds an opt-in **native Metal GPU backend (`GPU=metal`)** on top of **Halfwave**, bypassing D3D12/D3DMetal via a Wine unix-call Metal bridge ([tools/macos/metal-bridge.sh](tools/macos/metal-bridge.sh)), zero-copy `MTLResidencySet` / `mach_vm_remap` physical memory wrapping, serialized RTS0 root signatures converted through Apple's `libmetalirconverter`, wave64 lockstep lowering, row-band detiling, linked shader disk caching, and load-time `CLZERO` / SSE4a `insertq` translation. Upstream's D3D12/D3DMetal path stays intact when `GPU=metal` is not set.

**Source code only, nothing from the game.** You need your own copy of the game.

## Status (30 November 2026)

**What this fork adds (with `GPU=metal`):**
- Direct Metal command encoding, descriptor heap mirroring, two-level GPU page table, depth/stencil compute-writable twins, indirect draw/dispatch clamping, and `CAMetalLayer` presentation with an optional live FPS HUD overlay (`METAL_FPS_OVERLAY=0` to disable).
- Zero-copy XMem physical-section heaps backed by shared `MTLBuffer`s (`mach_vm_remap` / direct `SYS_mmap` detach with no per-page wineserver view churn) and GPU-synchronized deferred unmapping.
- Load-time translation of `CLZERO` clear loops (`NATIVE_CLEAR_LOOPS=1`) and SSE4a `insertq` (`NATIVE_SSE4A=1`) to native instructions instead of exception traps.
- Linked mesh+pixel shader disk caching, row-band parallel texture detiling, blit-based depth-twin sync, layered render targets/clears, `ClearUnorderedAccessView*`, GPU indirect `RECTANGLE_LIST` expansion, `EXPOSURE_REALTIME`, `ALPHA_LIGHT`, and `TEXTURE_BACK` readbacks (`gpu_errors=0`).
- **26–30 fps** across opening cutscenes and Mission 1 gameplay (`33.3–37.4 ms/frame`, `25–37 ms GPU`, `1.1–2.9 ms upload`, `~1%` wineserver CPU with `WINEMSYNC=1`, `gpu_errors=0`) on a MacBook Pro M5 Pro (64 GB), Series S profile at 1280×720.

**Inherited from upstream Halfwave:**
- The game loads the world and gives player control. Saved games load, free roam included.
- Sunlight and shadows are right, rooms have fill light, and characters and clothes draw.
- Screen reflections reach the picture: water reflects the sky, and the steel objects in the prison cell get light. The far reflection pass runs again, without the blocks it used to draw on water.
- The water simulation runs, so the boat's wake and spray show.
- Cutscenes are sharp up to the black bars; the blurred band along the bars is fixed.
- Night scenes have their coloured light (magenta, teal) and deep shadows again.
- The sunlit interview room at the start of the boat mission has deep shadows again, with the game's fog and light shafts kept.
- Controllers reach the game: Wine is built with SDL2. A contributor reports a wireless Xbox controller working; a DualShock 4 works here after one registry step (see [docs/macos.md](docs/macos.md#controls)), and a tester reports a DualSense working with the same step.

**Speed:**

| Place | Native Metal (`GPU=metal`, M5 Pro 64 GB, Series S 1280×720) | Upstream D3DMetal (M4 Pro 48 GB, Series X) | Upstream D3DMetal (M4 Pro 48 GB, Series S 1280×720) |
|---|---|---|---|
| Boot / menus & loading | 29–30 fps (`33.3–34.7 ms`, `1.5–4.5 ms GPU`) | — | — |
| Opening cutscene | **29.8–30.0 fps** (`33.3–33.6 ms`, `25.4–28.2 ms GPU`, `gpu_errors=0`) | — | — |
| Boat mission opening (cutscene) | **26–29 fps** (`34.7–38.9 ms`, `31–38 ms GPU`, `gpu_errors=0`) | 4.4–5.1 fps (4.9 fps at 1080p) | 7.5 fps (one run) |
| Driving the boat (play, warm cache) | **29.8–30.0 fps** (`33.3–33.6 ms`, `32.3–33.4 ms GPU`, `gpu_errors=0`) | 2.0 fps (1080p, median of 9-min run) | — |
| Prison checkpoint | not yet measured on `GPU=metal` | 2.8–3.4 fps (3.9 fps at 1080p) | 3.7–4.3 fps |

On `GPU=metal` with `WINEMSYNC=1` and direct-mapped `MetalPhysicalHeap` reservations, world entry and cutscene transitions stay smooth (~22–30 fps with warm caches and `~1%` wineserver CPU). On a first cold launch, shaders and Metal binary archives compile and cache on disk under `CACHE_DIR`.

Upstream D3DMetal notes (M4 Pro 48 GB, `main-mac`): prison numbers are for the still view once the camera has settled (2.3–2.8 fps in the first minute); on the newest launcher settings (since 29 November), the prison runs at 3.2–3.3 fps and the boat opening at 5.1 fps. Driving runs around 2 fps on D3DMetal because macOS/D3DMetal submissions spend most of the frame waiting between submissions.

**Not yet:**
- Broad native-Metal coverage and Series X speed. `GPU=metal` reaches ~25–27+ fps steady-state on Series S at 1280×720 (M5 Pro 64 GB), but higher-resolution Series X profiles (1440p→4K), long open-world driving runs, and lower-memory Macs still need benchmarking; upstream's default D3DMetal path remains ~2–5 fps.
- Some runs fall into a slow state partway through: about a third of the runs at the prison and at the boat (25 of 84 on 28 November; about 2.2 fps in the prison's first minute). Each GPU submission then waits 3 to 4 times longer inside macOS's GPU submit call while the GPU itself is mostly idle. Slow runs show one sign: macOS takes several gigabytes of the game's GPU memory out of wired memory (3 to 13 GB, against under 1 GB in most fast runs). Kernel call stacks of a slow run show the GPU driver, inside the submit call, first freeing wired memory and then wiring what the submission needs; a fast run almost never does either. The driver's code shows when: if the memory a submission still needs wired is more than the room left under macOS's system-wide wiring limit, the driver first evicts other GPU memory, and in slow runs it runs out of memory it may evict (its kernel log says "FAILED To Free" 52 to 140 times in each slow run checked, never in a fast one). It is not general memory pressure: giving up 6.5 GB of the game's other memory didn't prevent it. None of the GPU memory settings tried so far prevents it: macOS's collector of wired GPU memory off (3 of 8 runs still slow), a fixed 30 GB floor (3 of 10), that floor without the driver's own adjustment (1 of 7), and a 40 GB limit on wired GPU memory (4 of 7). Raising macOS's system-wide wiring limit, `vm.global_user_wire_limit` (about 38 GiB on a 48 GB Mac), removed this slow state in our runs: 0 of 7 boat runs, against about 40% before (M4 Pro, 48 GB). The launcher doesn't change it because it needs your password; see [Optional: the wire limit](#optional-the-wire-limit). A second, different slow state is macOS's App Nap: while the game's window is covered or not visible, macOS puts the game at low priority (3 of the same 7 runs). Turning App Nap off removed it in our test; see [Optional: App Nap](#optional-app-nap).
- A rare crash: in about 1 run in 27 the game's own watchdog stops it, minutes into the world (1 in 64 with zero-copy buffers off). One lead: some GPU work reads game memory that isn't mapped yet, and with zero-copy buffers its wrong results land in game memory instead of being thrown away (about 20 MB a frame in the prison cell). Not proven. Since the launcher turned on the null page (`NULL_PAGE=1`), none of those writes land any more at the prison or the boat; `WITHHELD_COPIES=1` (off, no speed cost) stays as a net for other scenes. A second lead has a fix since 29 November, from gdkrt for macOS (#434): work queued earlier now runs before a later wait in the same queue is checked, so the game can no longer wait forever at a barrier between two GPU queues, as 14 of our 21 crash logs show. Whether the crash is gone will take many more runs.
- In free roam some objects flicker black for one frame. The launcher fixes the main cause: a texture slot the game rewrites keeps its old texture until the new one is ready. It is not yet checked by eye in free roam. The launcher also keeps short button taps and lets the world run closer to real time; neither is tried in play yet.
- In one play run the controller stopped responding soon after driving began. The launcher now restarts a pad read that stops (`PAD_REARM=1`) and doesn't send the game's rumble to the pad, the likeliest cause; not tried with a pad yet.
- Ray tracing is on by default (`BVH_BUILDER=1`): the title builds its own ray-tracing structures, at about 1 fps against the stand-ins. Rooms seen through glass can look darker than expected at dusk; not yet compared with the console.
- Distant trees and buildings appear 5 to 35 s late after a camera cut, so wide shots miss them. Until then the game shows its own low-detail models. It paces its streaming per frame, so at our frame rate it takes many seconds; it will shorten as the speed goes up.
- After some cuts in the game's opening the picture stays white for 11 to 13 s on the game's own timing; the console recovers in about 2 s. The game's exposure catches up by its own capped time step, which is slow at our frame rate. The launcher now lets the exposure step by real time (`EXPOSURE_REALTIME=1`) and allows a longer time step (`TIME_STEP_MAX=0.25`): with both, the white lasts 3 to 4 s and the shots around it look right. The rest is the game's own fade.
- At night, walls get less cyan light from nearby lamps than on the console. One black patch on water.
- At 1920x1080 output the game's interface is drawn twice too large.

Recent changes: [WHATS-NEW.md](WHATS-NEW.md).

## How it works

| Part | What it does | Status |
|---|---|---|
| Loader | gdkrt's PE loader maps the game's Xbox Series executable into a Windows x64 process under Wine (Rosetta 2), translating `CLZERO` clear loops and SSE4a `insertq` to native code at load | ✅ |
| Console runtime | gdkrt's HLE layer stands in for the console's system libraries (`xgameruntime`, `d3d12_xs`, `xmem` physical heaps) | ✅ |
| GPU layer | Native Metal backend (`GPU=metal`) through Wine unix-call bridge (`gdkrt_metal.so`/`.dll`) bypassing D3DMetal, plus upstream's PC D3D12/D3DMetal fallback | ✅ world, sunlight, shadows, reflections · 🟡 ray tracing off by default |
| Shader recompiler | Recompiles RDNA 2 shaders to HLSL/DXIL with serialized RTS0 root signatures and wave64 lockstep lowering; converted directly by Apple's `libmetalirconverter` under `GPU=metal` | ✅ 374 shader tests + 53/53 Wine Metal GPU tests pass (0 skipped) |
| Textures | Detiles the console's tiled textures in parallel row bands for Metal private textures | ✅ |
| Speed | | ✅ **27.35 fps** Mission 1 steady-state (`GPU=metal`, M5 Pro 64 GB, Series S 720p) · 🟡 2–5.1 fps on upstream D3DMetal (M4 Pro) |

Tests: `cargo test --workspace` runs the native loader, formats, HLE, GPU, policy (`xtask`) and shader tests (`949 passed, 0 failed` across modified crates); Wine Metal GPU tests (`gdkrt-gpu` `metal::`) pass `53/53` with `0` skipped on Apple Silicon. [docs/macos.md](docs/macos.md) has the upstream Wine test details.

## Tested on

| Mac | Memory | Speed | Note | When (UTC) | Build |
|---|---|---|---|---|---|
| **MacBook Pro M5 Pro** | **64 GB** | **27.35 fps Mission 1 steady-state** (`36.6 ms/frame`, `26.5 ms GPU`, `2.4 ms upload`, `0.22 ms present`, `gpu_errors=0`); 29–30 fps menus/loading (Series S, 1280×720, `GPU=metal`) | This fork's native Metal backend (`macOS 27.2.1`, GPTK4 `libmetalirconverter`, warm cache) | 1 Dec 04:33 | `f27c246` |
| MacBook Pro M4 Pro | 48 GB | 3.2–3.3 fps prison, 5.1 boat opening cutscene (Series X); 4.2–4.3 game opening and 3.7–4.3 prison on Series S at 1280x720; 2.0 driving the boat at 1080p (27 Nov) | Upstream Halfwave test Mac (D3DMetal) | 29 Nov 18:57 | 44958bc |
| MacBook Pro M5 Pro | 24 GB | 4.1 fps prison cell (243 ms median; 4K output, scale 0.5, render targets sized by the scale, `ALIAS_BUFFERS=0`); 3.9 fps (259 ms) on f230de6 | "the new code is about 6% faster in the cell"; six switches on top gave nothing (1, 2, 3) | 28 Nov 10:03 | main-mac 5493962 + local patch |
| MacBook Air M5 | 16 GB | 1.9 fps at the start (Series S), slowing to 0.25 fps over a 20-minute run | "The best result I've seen on my 16 GB M5 MacBook Air" (report) | 27 Nov 01:24 | 8616bd6 + memory marks (#456) |
| MacBook Pro M2 Pro | 32 GB | 1.3 fps prison cell (2.7 fps at 1080p); 1.4 fps prologue yard (0.7 upstream) | "The picture is very close to your screenshot"; no world stall in 10 runs (1, 2) | 27 Nov 03:03 | main-mac + upstream #445 |
| Mac mini M5 Pro (Mac17,16) | 24 GB | 6.1 fps prison cell (163 ms median; 1080p output, scale 0.5); 5.1 fps (195 ms) before their picks; 4.1 fps (242 ms) on 27 Nov | Upstream picks, guard work and flights on; "21 minutes in the cell on the final build, with no panic and no crash" (PR #8, PR #2) | 28 Nov 03:46 | public main-mac cbf96d2 + 54 commits (PR #8) |
| MacBook Pro M5 Pro | 64 GB | 2.85 fps prison cell (~350 ms, release build); 2.2 fps while recording | Opening cell to the guard with player control; "a backlit player goes near-black" (clip) | 27 Nov 07:27 | their integration branch (main d2b4889 + patches) |
| M4 (model not given) | 16 GB | 1.1–1.4 fps prison cell (750–880 ms, GPU-bound; Series S, 720p output) | Inmates whole; with level 8 "0 dropped mesh pairs from the intro to the cell", haze gone with `estimate:0.7` + `AMBIENT_AIR=1.5` (1, 2) | 27 Nov 14:06 | current main + our mesh row merge levels 3–8 |
| MacBook Pro M5 Pro | 48 GB | 1.9 fps scripted opening (529 ms median, 342 ms GPU; Series X, warm run) | Port of our mesh row merge: all four ground pairs link, "no dropped mesh draws" (comment) | 27 Nov 14:57 | main a31fcca1 + #578 |
| MacBook Pro M4 Pro (Mac16,8) | 48 GB | 3.2-3.3 fps prison cell, standing (304-312 ms average, 296-304 ms median, ~116 ms GPU; Series X) with `QUICK_SYNC=1 DISJOINT_SPANS=1 CENSUS_FAST=1`; 2.9-3.0 fps (332-348 ms) without | "The gain holds here", 9.5% on the means; brief darkening unchanged (comment) | 29 Nov 09:55 | main 8e1c08e |
| M5 (model not given) | 16 GB | 2.7 fps (369 ms median, 113 ms GPU; Series S, native 720p) with `LOOP_ENTRY_EXIT=1`; 1.8 fps (559 ms) without | Strand hair pass `CS_VisHair` no longer spins to the loop cap, "with the same picture" (comment) | 27 Nov 18:28 | upstream PR #610 |
| MacBook Pro M1 Max | 32 GB | 1.0 fps prologue cell (1,044 ms average; Series X, 1080p output) | World draws with upstream #514 (`BARRIER_AFTER_CAP=1`); white flashes, grey skin, an occasional crash (clip) | 27 Nov 18:52 | main 2bb3ae9 + upstream #499, #500, #514 |
| MacBook Pro M1 Pro | 16 GB | 2.0–2.2 fps prison cell (454–500 ms a frame, minutes 4–10; Series S, 1280x720 output) with `VIEW_INLINE=all`; 1.7–1.9 fps without (three 15-minute runs a side); 0.6–0.9 fps on 27 Nov | The view table "stays at about 8,800 entries (4 MB)" instead of 2.4 GB (PR #19, issue #7) | 29 Nov 02:23 | public main-mac 9cc9594 + 29 commits (PR #19) |
| MacBook Pro M1 Pro (MacBookPro18,1) | 16 GB | 0.70–0.85 fps prison cell (1.2–1.5 s a frame; Series S, 1080p output, `ALIAS_BUFFERS=0`); `PATCH_WIDE` and `caffeinate` make no difference, 0.20 fps was a slow-mode run | Four runs on one binary (comment) | 28 Nov 11:40 | main-mac 5493962 + picks + 18 upstream PRs |
| M5 Pro (model not given) | 48 GB | 3.1 fps prison room, standing (318 ms, 163 ms GPU; Series X, 720p output) with `LOOP_ENTRY_EXIT=1`; 2.4 fps (409 ms) without | GPU time per pipeline: hair pass `CS_VisHair` 74 ms a frame, "nothing stands out" after the next one (comment) | 27 Nov 23:59 | main d1609d9 + upstream #646 (diagnostics) |
| M5 Max (model not given) | 48 GB | 5.0 fps prologue (200–213 ms median; Series X, 1080p output, scale 0.5) with `ALIAS_BUFFERS=1` + flights; 4.2–4.4 fps (225–241 ms) with `ALIAS_BUFFERS=0` | "Keeping zero-copy buffers with flights was about 11% faster"; no null-read crash in 7 runs (comment) | 28 Nov 17:41 | main-mac 9f8a9b6 + PR #8 settings |
| Mac Studio M3 Ultra | 512 GB | 2.95 fps opening sequence (Series S, FSR 1280x720 to 1920x1080) | Local changes on top; the XEN fork ran 8.1 fps in the prison on the same Mac (issue #15) | 28 Nov 18:00 | main-mac 834f816 + local changes |
| MacBook Pro M1 Max (MacBookPro18,2) | 64 GB | 2.8–2.9 fps prison cell, standing (345–355 ms, 150–154 ms GPU; Series S, 1280x720 output); 2.3–2.5 fps (393–427 ms) with a hand port of upstream #694 `HEAP_WALK_CACHE=1` | The cached walk halves the textures step, but "GPU time rises 150 → ~195 ms" (report) | 29 Nov 03:31 | main-mac 9f9722b + local port of #694 |
| MacBook Pro M4 Max (Mac16,5) | 128 GB | 3.2 fps (312 ms, 90 ms GPU; Series S, 1920x1080 output); 3–4 fps prison cell, standing (233–328 ms; Series X, 1728x972) | "No crash observed during session"; title screens at ~30 fps (report); later 14.6 fps (68 ms) in a cutscene before the cell, DualSense working with `DisableHidraw` (report, scene) | 29 Nov 17:56 | main-mac 43f6c9b |

Tried it on your Mac? Post your Mac, memory and fps in issue #1 and we'll add a row.


More pictures, questions and results from other Macs: issue #1.

## Mac efforts

Public the title efforts for Apple Silicon that we know of. Each status is that project's own claim, taken from its README and issues; checked daily, last on 29 Nov 2026.

| Project | Approach | Status, as stated | Speed, as reported |
|---|---|---|---|
| [gdkrt for macOS](https://github.com/pragyaangaur) | gdkrt + Wine + D3DMetal | Player control in the prologue cell on several testers' Macs, from a 16 GB M1 Pro to an M5 Max; not playable yet | About 0.2 to 1 s a frame on most Macs; about 310 ms (3.2 fps) in the prison cell on an M4 Pro, 48 GB (Series X, 720p output, #131); about 6 fps on an M1 Max, 32 GB, with its memory switch set |
| [64bitMango/gdkrt-macOS](https://github.com/64bitMango) | gdkrt + Wine + D3DMetal | A fork of gdkrt for macOS with more speed work; not playable yet | About 201–209 ms a frame (4.8–5 fps) on an M5 Pro, Series S profile with the PC upscaler |
| [Native-Gdkrt-macOS](https://github.com/LakshanSivakumar/Native-Gdkrt-macOS) | Native: no Wine, straight to Metal | Menus at 30 fps natively; the prologue runs into the world without crashing; the world reaches the window but far too dark, with broken geometry | About 1 fps in the world, 1 to 3 in its progress table (Mac not named) |
| [MetVL](https://github.com/cloverfield11/MetVL) | Native: gdkrt's loader under Rosetta 2, own Metal window | The game's code runs and presents frames; Direct3D 12 to Metal translation not started yet | None reported for the world |
| [Halfwave (upstream)](https://github.com/halfwave50) | gdkrt + Wine + D3DMetal | Player control, lit world, saves load | About 2 fps driving, 2.8–3.4 fps in the prison cell and up to 5.1 in cutscenes on an M4 Pro, 48 GB (more in "Tested on") |
| **This fork (`0xjohnnydev/gdkrt-macOS-halfwave50`)** | gdkrt + Wine + native Metal unix-call bridge (`GPU=metal`) | Fork of Halfwave; Mission 1 gameplay & saves load cleanly with zero GPU errors | **27.35 fps** Mission 1 steady-state (`36.6 ms`, `26.5 ms GPU`) on an M5 Pro, 64 GB (Series S, 1280×720) |

Know another one? Tell us in issue #1.

## Try it

You need:
- An Apple Silicon Mac. Confirmed working with 16 GB (MacBook Air M5) and up; see "Tested on".
- macOS 15 or newer.
- [Homebrew](https://brew.sh).
- About 15 GB of free space.

1. Get the code:
   ```bash
   git clone https://github.com/64bitMango/gdkrt-macos.git
   cd gdkrt-macos
   ```
2. Download Apple's **Game Porting Toolkit**, version 4.0 beta 3 or newer, from [Apple's developer downloads](https://developer.apple.com/download/all/?q=game%20porting%20toolkit). A free Apple account works. Leave the `.dmg` in Downloads, unopened.
3. Build everything:
   ```bash
   ./setup.sh
   ```
   The first run takes about an hour. If it stops, fix what it says and run it again.
4. Point `game_dir` in `gdkrt.toml` at your game folder. Keep the game's folder layout as it is (`pack/<name>/<name>.rpf`); don't flatten or symlink it.
5. Build the Metal bridge once, then start the game on the native Metal backend with the measured defaults (below):
   ```bash
   sh tools/macos/metal-bridge.sh target/metal <path-to-x86_64-w64-mingw32-clang>
   GAME_EXE=<the executable's file name> tools/macos/play-metal.sh   # or: tools/macos/play-metal.sh <full path to the executable>
   ```
   `play-metal.sh` takes the executable from `game_dir` in `gdkrt.toml` when you give only its file name in `GAME_EXE`, adds `--console series-s` unless you pass `--console`, and `RUN_LOG=<file>` writes the log to that file (keep it outside the repository). Any switch you set yourself wins over the defaults.

   Or start with upstream D3DMetal settings (`tools/macos/play-main-mac.sh <the game's executable>`), or set the native Metal backend up by hand:
   ```bash
   # Build gdkrt_metal.so (macOS arm64 unix lib) and gdkrt_metal.dll (PE stub)
   sh tools/macos/metal-bridge.sh target/metal <path-to-x86_64-w64-mingw32-clang>

   # Launch with native Metal, load-time CLZERO/SSE4a translation, and Apple's libmetalirconverter
   GPU=metal \
   METAL_DLL="Z:$(pwd | tr '/' '\\')\\target\\metal\\x86_64-windows\\gdkrt_metal.dll" \
   WINEDLLPATH="$(pwd)/target/metal:${WINEDLLPATH:-}" \
   MSC_LIB="<path-to>/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib" \
   NATIVE_CLEAR_LOOPS=1 NATIVE_SSE4A=1 \
   tools/macos/play-main-mac.sh <the game's executable> --console series-s
   ```
   Set `METAL_FPS_OVERLAY=0` to hide the top-left FPS HUD pill, or `METAL_NO_CACHE=1` to bypass the on-disk Metal IR / binary archive cache.

   For controllers, rerun `./setup.sh` on older installs to add SDL2 support, then reconnect the pad and restart the game. No controller? The keyboard drives a stand-in pad; see [Controls](#controls) below.

## Launcher defaults

`tools/macos/play-metal.sh` sets these, then hands over to `tools/macos/play-main-mac.sh`, which sets the rest. Every value is only a default: set the variable yourself (`BVH_BUILDER=0 tools/macos/play-metal.sh`) to override it, or set it empty to drop it. Each switch is explained in [docs/macos.md](docs/macos.md).

**Native Metal backend and CPU (`play-metal.sh`)**

| Variable | Default | What it does |
|---|---|---|
| `GPU` | `metal` | The native Metal backend instead of D3DMetal |
| `METAL_DLL`, `MSC_LIB` | paths under `target/` | The bridge's PE stub and Apple's `libmetalirconverter` |
| `NATIVE_CLEAR_LOOPS`, `NATIVE_SSE4A` | `1`, `1` | `CLZERO` loops and SSE4a `insertq` translated at load instead of trapping |
| `WINEMSYNC` | `1` | Mach-semaphore sync in Wine |
| `LIMIT_EXITS`, `RELAX_FLOAT`, `INDIRECT_UNFILLED` | `1`, `safe`, `1` | Shader loop limits, host float rules where exact, unfilled indirect arguments (from 64bitMango) |
| `MOUSE_LOOK` | `1` | The mouse turns the camera (`0`: off; a number is the sensitivity) |

**Lighting and ray tracing**

| Variable | Default | What it does |
|---|---|---|
| `BVH_BUILDER` | `1` | The title's own ray-tracing structures are built, so its ray-traced light (screen probes, light for glass and fog, local light shadows) works: shade near the camera gets bounce light and glass is see-through. About 1 fps slower (24.6 against 25.4 fps from the same save) |
| `UAV_SIZE_LEVEL0` | `1` | Size queries on writable images ask for level 0 in every shader (Metal answers 0 otherwise; blocky shadow tiles) |
| `EXPOSURE_REALTIME`, `TIME_STEP_MAX` | `1`, `0.25` | Exposure and the world step by real time, so the picture recovers from cuts in about 2 s |
| `PLACED_TWIN`, `PLACED_AT_ONCE` | `1`, `keep` | Screen reflections read the written texture; a moved texture keeps its old one until the new is ready (no black flashes) |
| `DESCRIPTOR_AS_DATA` | `1` | Water simulation gets its time step (wakes and spray) |
| `NO_DEPTH_WRITE` | `edc1cad8ffb79bc9` | The bar-filling program writes no depth (no blurred band along cutscene bars) |
| `AMBIENT_FLOOR`, `AMBIENT_REFLECT_FLOOR`, `AMBIENT_SKY` | `0.1`, `0.15`, `0.36,0.01,0.4` | Levels for the ambient stand-in; used only with `AMBIENT=estimate` |
| `TEXTURE_BACK` | `256x256f41,256x256f16,64x64f16,128x128f36` | Textures of these sizes and formats copied back to title memory |

`CODE_TABLE_LOADS=1` is left off: in testing it turned the picture white at about 2 fps. To go back to the stand-ins used before ray tracing: `BVH_BUILDER=0 AMBIENT=estimate ALPHA_LIGHT=0 RAY_SKIP=activate,shadow`.

**Shaders and GPU work**

| Variable | Default |
|---|---|
| `HALVES_LOCAL`, `HALVES_SHARED_LDS`, `HALVES_EXCHANGE`, `HALVES_WALK`, `HALVES_LDS_ROUNDS`, `HALVES_WHOLE_WAVE` | `1` each (64-lane console waves on Apple's 32-lane SIMD groups) |
| `HALVES_WHOLE_WAVE_LDS` | seven shader hashes, see `play-main-mac.sh` |
| `SHADER_OPT`, `QUAD_SWAP`, `METAL_BC_CASTS` | `64`, `1`, `1` |
| `METAL_SERIAL_COMPUTE` | `pipeline` (dispatches in order except a program's own consecutive batches) |
| `BATCH_CLAMPS`, `MESH_FIRST_COUNT`, `SKIP_PIPELINES` | `1`, `1`, empty |
| `PRESENT_PLANE`, `PRESENT_COMPOSITE` | `0`, `1` with `--console series-s` (world plane with subtitles over it) |

**Memory, streaming and threads**

| Variable | Default |
|---|---|
| `PATCH_MASKED`, `FAULT_TRACKING`, `GUARD_LOOKUP`, `NULL_PAGE`, `VETTED_PAGES`, `WATCH_RUNS`, `OPENED_FAULTS` | `all`, `1`, `1`, `1`, `1`, `1`, `1` |
| `ALIAS_BUFFERS`, `COPY_ORDER`, `NMT_COPIES`, `VIEW_INLINE` | `1`, `split`, `locks`, `all` |
| `HEAP_LOCKS`, `HEAP_SYNC_THREADS`, `HEAP_SYNC_FAST` | `1`, `4`, `1` |
| `ASYNC_SUBMIT`, `ASYNC_PREWARM`, `ASYNC_HEAP_SYNC`, `ASYNC_SIGNALS`, `ASYNC_SETTLE_ALL` | `1` each |
| `CENSUS_FAST`, `CENSUS_BATCH`, `SLOT_STEPS` | `1`, `1`, `batch` |
| `MAPDATA_BUDGET`, `DSTORAGE_ORDER` | `40`, `1` |
| `METAL_HOT_PEEK`, `METAL_QUIET_LIST`, `METAL_TAKE_MANY` | `3`, `1`, `1` (the once-a-frame texture refresh) |
| `WATCH_STRIPES`, `WATCH_BATCH`, `METAL_REFRESH_BATCH`, `METAL_TEXTURE_SHARDS`, `METAL_UPLOAD_WEIGHT` | `1` each (write-watch locks, from macbox-gdk) |

**Input**

| Variable | Default | What it does |
|---|---|---|
| `KEYBOARD` | `classic` | Classic PC key layout for the keyboard's stand-in pad (`0`: the plain layout) |
| `KEYS` | `20:Enter,30:Enter,40:Enter` | Presses Enter on the first screens; `KEYS=` turns it off |
| `INPUT_LATCH`, `INPUT_REFOCUS`, `INPUT_WATCH` | `1` each | Short taps are kept; keys held when focus returns wait for release |
| `STICK_DEADZONE` | `0.15` | Stick dead zone |
| `PAD_REARM`, `PAD_RUMBLE` | `1`, `0` | A pad read that stops is restarted; rumble is not sent to the pad |

**Off by default, worth knowing:** `FRAME_GEN=1` (MetalFX frame interpolation, macOS 26+; unfinished), `METAL_STATS=1` (per-frame GPU and CPU stats), `METAL_FPS_OVERLAY=0` (hides the FPS pill), `RENDER_SCALE=0.5` (faster, softer), `OUTPUT=1920x1080` (lower output resolution).

## Controls

Pads come from XInput (slots 0 to 3). While no pad is connected, the keyboard drives one stand-in pad, only while the game's window has focus.

### Keyboard: classic PC keys (`KEYBOARD=classic`, the launcher's default)

The stand-in pad follows classic PC defaults. The grave accent key (`` ` ``) swaps between the on-foot and vehicle layouts; it starts on foot.

| Key | On foot | In a vehicle |
|---|---|---|
| W / S | Left stick up / down (walk) | Right / left trigger (accelerate, brake) |
| A / D | Left stick left / right | Left stick left / right (steer) |
| Left mouse button | Right trigger (fire) | Left shoulder (drive-by) |
| Right mouse button | Left trigger (aim) | Left shoulder |
| Left Shift | A (sprint) | Left stick up (lean forward) |
| Left Ctrl | Left stick click (stealth) | Left stick down (lean back) |
| Space | X (jump) | Right shoulder (handbrake) |
| Q | Right shoulder (cover) | D-pad left (radio) |
| E | D-pad right (context action) | Left stick click (horn) |
| H | | D-pad right (headlights) |
| X | | A (duck) |
| Number pad 8 / 5, 4 / 6 | | Left stick up / down, left / right (pitch, roll) |
| F | Y (enter or leave a vehicle) | the same |
| R | B (reload, melee; cinematic camera) | the same |
| Tab | Left shoulder (weapon wheel) | the same |
| C | Right stick click (look behind) | the same |
| V, M | View (camera; held: interaction menu) | the same |
| Caps Lock | Both stick clicks (special ability) | the same |
| Up, T | D-pad up (phone) | the same |
| Down, Left Alt, Z | D-pad down (character switch, radar) | the same |
| Left, G | D-pad left | the same |
| Right | D-pad right | the same |
| Enter / Backspace | A / B (accept, back) | the same |
| Esc, P | Menu (pause) | the same |
| I / K, J / L | Right stick (camera) | the same |
| Mouse movement | Right stick (camera), with `MOUSE_LOOK` | the same |

Not reachable from a pad: the number keys and mouse wheel for weapons, F5 to F8, and an aircraft's rudder on A and D (they roll it here).

### Keyboard: plain layout (`KEYBOARD=0`, also used by scripted `KEYS`)

| Key | Pad input | Key | Pad input |
|---|---|---|---|
| W / S | Left stick up / down | Enter | A |
| A / D | Left stick left / right | Backspace | B |
| I / K | Right stick up / down | X / Y | X / Y |
| J / L | Right stick left / right | Arrow keys | D-pad |
| Z / C | Left / right trigger | Q / E | Left / right shoulder |
| F / H | Left / right stick click | Esc / Tab | Menu / View |

### Controllers

Wine is built with SDL2, so Xbox and PlayStation pads reach the game through XInput with the standard Xbox layout (on a PlayStation pad: Cross = A, Circle = B, Square = X, Triangle = Y, L1/R1 = shoulders, L2/R2 = triggers, Options = Menu, Share/Create = View, touchpad click is not used). The launcher restarts a pad read that stops (`PAD_REARM=1`), uses a stick dead zone of 0.15 (`STICK_DEADZONE`), and sends no rumble (`PAD_RUMBLE=0`; set `PAD_RUMBLE=1` to try it).

PlayStation pads (DualShock 4, DualSense) need one registry value in the game's Wine prefix, set once with no game running:

```sh
WINEPREFIX=target/wineprefix-play target/wine-cx/bin/wine reg add \
  "HKLM\System\CurrentControlSet\Services\winebus" /v DisableHidraw /t REG_DWORD /d 1 /f
```

Tested: DualShock 4 over USB and Bluetooth, DualSense (user report), wired and wireless Xbox pads. Pair the pad with macOS first; rerun `./setup.sh` on an older install to add SDL2. More in [docs/macos.md](docs/macos.md#controls).

### Optional: the wire limit

Only for Macs with 48 GB or more. Needs `sudo`. Lasts until you restart the Mac.

```sh
sysctl vm.global_user_wire_limit                      # note the current value first
sudo sysctl vm.global_user_wire_limit=68719476736     # 64 GiB, only if the value is lower
```

- Note the current value first. Raise it to 68719476736 (64 GiB) only if it is lower; if it's already 64 GiB or more (Macs with more memory), leave it as it is. Don't set it higher than 64 GiB. On a 64 GB Mac, 64 GiB is all of its memory: untested there, so leave it unless your runs slow down.
- To undo before a restart, set the value you noted.
- It raises the system-wide limit on memory that programs may lock in RAM. It doesn't change how much the game or the GPU uses (`iogpu.wired_limit_mb` stays as it is).
- On Macs with less than 48 GB it is untested, and we give no value. A limit near the Mac's memory lets programs lock almost all of it, and that can hang the Mac.

### Optional: App Nap

No `sudo`. It stays until you undo it and takes effect from the game's next launch.

```sh
defaults write -g NSAppSleepDisabled -bool YES     # App Nap off
defaults delete -g NSAppSleepDisabled              # undo
```

- It turns App Nap off for all your apps, not only the game, so apps in the background use a little more power.
- In our test the first launch after it never entered App Nap and had no low-priority samples. One launch so far.
- A fix inside our Wine, for the game alone, is planned.

### If runs slow down partway

Two signs tell the two causes apart. Run these right after a slow run. Type `/usr/bin/log` in full: in zsh, plain `log` is a different command.

```sh
# Wire limit: above 0 means the GPU driver evicted the game's memory
/usr/bin/log show --last 30m --predicate 'process == "kernel" AND eventMessage CONTAINS "FAILED To Free"' | grep -c "FAILED To Free"
# App Nap: above 0 means macOS throttled the game
/usr/bin/log show --last 30m --predicate 'process == "runningboardd" AND eventMessage CONTAINS "Set AppNap state" AND eventMessage CONTAINS "wine"' | grep -c "cpu:Y"
```

[docs/macos.md](docs/macos.md) explains every Mac fix and problem in detail.

## Fork additions (`GPU=metal`)

| Area | Change | Commit |
|---|---|---|
| CPU traps (`CLZERO`, `insertq`) | Translates the title's `CLZERO` clear loops and SSE4a `insertq` instructions to native x64/SSE2 at load (`NATIVE_CLEAR_LOOPS=1`, `NATIVE_SSE4A=1`) | `e7a288c` |
| Linked shader cache | Caches linked mesh+pixel shader translations on disk alongside single-stage entries | `9c7c97a` |
| Parallel texture detiling | Adds row-band detiling helpers to `gdkrt-formats` for dirty-page partial uploads and rayon-parallel large frames | `c3d31e5` |
| Shader compiler for Metal | Serialized RTS0 root signatures, device-coherent views, and wave64 lockstep lowering (`emit::root`, `emit::lockstep`) | `575d759` |
| Wine unix-call Metal bridge | Objective-C / MinGW bridge (`tools/macos/metal-bridge.sh`) driving Metal directly with `MTLResidencySet`, shared heaps, binary archive caching, and FPS HUD overlay | `5a27270` |
| Shared root-signature layout | Extracts backend-agnostic root-signature layout builder shared by D3D12 and Metal | `37db9f0` |
| Native Metal GPU backend | Full opt-in `GPU=metal` backend: zero-copy memory/physical-section heaps, page table, descriptor mirroring, command recording/submission, textures/depth twins, and pipelines | `f27c246` |

## Upstream Halfwave fixes

| Problem | Fix | Commit |
|---|---|---|
| No direct sunlight | Packed 16-bit textures that D3DMetal can't store to are kept as R8G8B8A8 (from Belobug's fork) | 010f0f9 |
| Characters and clothes missing | Mesh pipelines that were just over Metal's limit now fit | df9aab4, f1f590a |
| Black bands in sunlight | The tile-list programs run exactly | e566e1d |
| Dark rooms | Estimated fill light with a minimum level (`AMBIENT=estimate`); replaced by default by the title's own ray-traced light (`BVH_BUILDER=1`) | 9158460 |
| Blocky shadow edges | Shadow programs get their image size (`UAV_SIZE_LEVEL0=1`, now every program) | in `play-main-mac.sh` |
| Slow buffer copies | Many of the game's buffers are shared with the GPU instead of copied every frame (`ALIAS_BUFFERS=1`) | f517ed2 |
| Threads waiting on one lock | The list of what each shader resource slot reads is updated in batches, once per barrier (`CENSUS_FAST=1`); about 20% faster in the prison cell | bee1f89 |
| No screen reflections | The game writes its reflection image through one texture and reads it through a second view of the same memory; that view now uses the written texture (`PLACED_TWIN=1`), with a minimum reflection level of 0.15 | 5b2830a |
| Objects black for one frame | When the game moves a texture and rewrites its shader slot, the slot no longer stays empty until a shader has read it: it keeps its old texture until the new one is ready (`PLACED_AT_ONCE=keep`) | f298867, c4a2248 |
| No wake or spray on water | A water-simulation program that reads raw descriptor data as numbers now translates, so the simulation gets its time step (`DESCRIPTOR_AS_DATA=1`, from ScarlettMac) | e6b84a0 |
| Blocks on water in far reflections | The programs that sort and count rays work across the console's 64-lane wave instead of as two 32-lane halves that raced each other, so the far reflection pass runs again (`HALVES_WHOLE_WAVE=1`) | 8320ecd, e6418b1, 392cd27 |
| Blurred band along the cutscene bars | The program that fills the black bars wrote the nearest depth into the bar rows, and the depth-of-field pass spread that as blur into the picture. That one program no longer writes depth (`NO_DEPTH_WRITE=edc1cad8ffb79bc9`) | 33fb877 |
| Washed-out night colour | The fill light's minimum at night is 0.01 instead of 0.05, so the lamps' coloured light wins over it (`AMBIENT_SKY=0.36,0.01,0.4`) | in `play-main-mac.sh` |
| Grey veil over sunlit rooms | The game lights its fog, glass and hair from a ray-traced light volume. With no ray-tracing structures built, every ray misses and takes open-sky light, so rooms got a grey veil. Our pass cleared that volume (`ALPHA_LIGHT=0`); with the structures now built (`BVH_BUILDER=1`) glass and fog are lit by the title again, so it is off by default | 97ebdbe |
| Controllers not seen by the game | Wine is built with SDL2, so pads reach the game's XInput (PR #20 by cgaspart, a port of gdkrt for macOS #466 by AMRL-JV). PlayStation pads also need one registry value (`DisableHidraw`, in the docs) | 1f7a50e, 12503a1 |

Merged into [gdkrt for macOS](https://github.com/pragyaangaur): the sunlight fix (#478) and the shadow-edge fix (#488).

## Develop or fork it

[DEVELOPING.md](DEVELOPING.md) covers how the work is done: one fix per commit with its source named, new code behind switches, measuring, and the asset rule. AI coding tools can start from [AGENTS.md](AGENTS.md).

## Credits and licence

This fork builds on:
- [Halfwave (`halfwave50/gdkrt-macOS-halfwave50`)](https://github.com/halfwave50) — the upstream macOS repository this fork is based on (`main-mac` @ `a8aecd4`)
- [gdkrt](https://github.com/Marvisak) by Marvisak
- [gdkrt for macOS](https://github.com/pragyaangaur) by pragyaangaur and its contributors. Its own README has more on how it works, testing and debugging switches.
- The forks by hyphennn, Belobug, DexNom, myokex, avatarmanz, 64bitMango, darkworldhm, trustno1-coder and paveledits (ScarlettMac)

The licence is GPL-3.0 ([LICENSE](LICENSE)).
