# Architecture

```
 user's files (outside repo)             gdkrt
 ───────────────────────────             ─────────────────────────────────────────
 game assets ──────────────────────────► gdkrt-pipeline + gdkrt-title
                                         (gdkrt-formats, gdkrt-shader)
                                                    │
                                                    ▼
                                         cache_dir: converted data
                                                    │
 game executable ─► gdkrt-loader ────► title code (native x86-64)
                    prepare, map, bind      │ imports
                                            ▼
                                         gdkrt-hle ── host Windows (shared APIs)
                                            │ D3D12.X
                                            ▼
                                         gdkrt-gpu ─► host D3D12
                                            │ shaders at pipeline creation
                                            ▼
                                         gdkrt-shader ◄─► cache_dir
```

Shaders are translated when the title creates a pipeline, from the bytes it
passes, wherever it loaded them from (executable, archive, memory).
Converting them ahead of time from files is only a warm-up.

## Crates

| Crate | Role |
|-------|------|
| `gdkrt-core` | config, asset-policy guard, logging |
| `gdkrt-pe` | read-only PE32+ and import-library analysis |
| `gdkrt-loader` | prepare, map, bind and start the title image |
| `gdkrt-hle` | console API implementations, host pass-through policy |
| `gdkrt-gpu` | D3D12.X packet streams and GPU memory → host D3D12 (skeleton) |
| `gdkrt-shader` | Xbox shader containers → host shaders |
| `gdkrt-formats` | texture layouts, BCPack, audio codecs (skeleton) |
| `gdkrt-pipeline` | converter trait, content-addressed cache |
| `gdkrt-title` | the title-specific formats, build identities, hooks |
| `apps/gdkrt` | command-line front end |
| `xtask` | asset-policy check, git hooks |
| `tests/fixtures/hle-probe` | a stand-in "title" (our own code) for loader tests |

Everything except `gdkrt-title` is platform-level and can be tested with
any Xbox Series title.

## Import resolution

For every `dll!function` the title imports, in order:

1. our implementation in `gdkrt-hle::modules` (always wins);
2. the host's own function, if `HostPolicy` allows that DLL;
3. a generated stub that names the import when called (`--unimplemented
   trap` breaks into the debugger and aborts; `zero` logs once and returns 0).

`gdkrt census` shows this classification without running anything.
