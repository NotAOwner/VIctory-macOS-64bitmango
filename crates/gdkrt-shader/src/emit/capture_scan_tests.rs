//! Read-only capture scan, the first check for any shader-fix port: runs our
//! own front end (`range::build` + `resource::track`) over every shader
//! container (`*.cdxil`) in `CAPTURE_SCAN_DIR` and counts the constructs a
//! fix changes; one line per shader goes to `CAPTURE_SCAN_OUT`. Ignored by
//! default and does nothing without `CAPTURE_SCAN_DIR`. It reads game shaders
//! in place (frame recordings under state/<folder>/captures/, CLAUDE.md rule 3):
//! never point CAPTURE_SCAN_OUT into the repository.
//! First use (28 Nov): upstream #3715 (an inverted immediate-sampler LOD
//! range) and #3716 (texel coordinates with explicit gradients;
//! FORCE_UNNORMALIZED immediate samplers): 0 cases in 19,108 containers.
//! Usage: CAPTURE_SCAN_DIR=<captures>/containers CAPTURE_SCAN_OUT=<file outside git>
//!   cargo test -p gdkrt-shader --lib capture_scan -- --ignored --nocapture
use crate::gfx10::Fields;
use crate::native::HwStage;
use crate::resource::{Role, Source};
use std::collections::BTreeMap;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[derive(Default)]
struct Tally {
    hits: BTreeMap<&'static str, (usize, usize)>,
}

impl Tally {
    fn add(&mut self, what: &'static str, n: usize) {
        if n > 0 {
            let e = self.hits.entry(what).or_default();
            e.0 += 1;
            e.1 += n;
        }
    }
}

#[test]
#[ignore]
fn capture_scan() {
    let Ok(dir) = std::env::var("CAPTURE_SCAN_DIR") else {
        return;
    };
    let out = std::env::var("CAPTURE_SCAN_OUT").unwrap();
    let mut per = std::fs::File::create(&out).unwrap();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
        .collect();
    files.sort();
    let mut t = Tally::default();
    let (mut built, mut tracked, mut failed) = (0usize, 0usize, 0usize);
    let mut names = BTreeMap::<&'static str, usize>::new();
    for path in &files {
        let hash = path.file_stem().unwrap().to_string_lossy().to_string();
        let bytes = std::fs::read(path).unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| scan_one(&bytes)));
        let Ok(Some(one)) = r else {
            failed += 1;
            continue;
        };
        built += 1;
        if one.tracked {
            tracked += 1;
        }
        for (n, k) in &one.names {
            *names.entry(n).or_default() += k;
        }
        let mut line = Vec::new();
        for (what, n) in &one.hits {
            t.add(what, *n);
            if *n > 0 {
                line.push(format!("{what}={n}"));
            }
        }
        if !line.is_empty() {
            writeln!(per, "{hash} {:?} tracked={} {}", one.stage, one.tracked, line.join(" "))
                .unwrap();
        }
    }
    println!(
        "containers {} built {built} tracked {tracked} unreadable {failed}",
        files.len()
    );
    for (what, (shaders, sites)) in &t.hits {
        println!("{what}: {shaders} shaders, {sites} sites");
    }
    for (n, k) in &names {
        println!("op {n}: {k}");
    }
}

struct One {
    stage: HwStage,
    tracked: bool,
    hits: Vec<(&'static str, usize)>,
    names: BTreeMap<&'static str, usize>,
}

fn scan_one(container: &[u8]) -> Option<One> {
    let c = crate::dxbc::Container::parse(container).ok()?;
    let dxil = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC))?;
    let native = crate::native_programs(dxil.data)
        .ok()?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))?;
    let (p, st) = crate::range::build(&native.patched_code(), native.wave64, native.vgprs).ok()?;
    let mut h = BTreeMap::<&'static str, usize>::new();
    let mut names = BTreeMap::<&'static str, usize>::new();
    // Raw ISA, no descriptor tracing: every image instruction.
    for b in &p.blocks {
        for inst in &b.insts {
            if let Fields::Image { unorm, .. } = &inst.fields {
                let n = inst.name();
                *names.entry(n).or_default() += 1;
                if *unorm {
                    *h.entry("isa_unorm_any").or_default() += 1;
                    if n.starts_with("image_sample") || n.starts_with("image_gather") {
                        *h.entry("isa_unorm_sample").or_default() += 1;
                    }
                    if matches!(n, "image_sample_d" | "image_sample_d_cl") {
                        *h.entry("isa_unorm_sample_d").or_default() += 1;
                    }
                }
                if matches!(n, "image_sample_d" | "image_sample_d_cl") {
                    *h.entry("isa_sample_d").or_default() += 1;
                }
            }
        }
    }
    let res = crate::resource::track(&p, &native.layout, native.stage, st.as_ref().ok());
    let tracked = res.is_ok();
    if let Ok(res) = res {
        for d in res.descriptors.iter().filter(|d| d.role == Role::Sampler) {
            let inst = &p.blocks[d.site.0].insts[d.site.1];
            let name = inst.name();
            let unorm = matches!(inst.fields, Fields::Image { unorm: true, .. });
            let leaves = d.source.leaves();
            let consts: Vec<&Vec<u32>> = leaves
                .iter()
                .filter_map(|s| match s {
                    Source::Constant(w) => Some(w),
                    _ => None,
                })
                .collect();
            if consts.is_empty() {
                *h.entry("sampler_from_memory").or_default() += 1;
                continue;
            }
            *h.entry("sampler_immediate").or_default() += 1;
            let bits = |w: u32, at: u32, n: u32| w >> at & ((1 << n) - 1);
            let mut force = Vec::new();
            for w in &consts {
                if w.len() < 3 {
                    continue;
                }
                let mip = bits(w[2], 26, 2);
                let (lo, hi) = (bits(w[1], 0, 12), bits(w[1], 12, 12));
                if mip != 0 && lo > hi {
                    *h.entry("3715_inverted_lod_immediate").or_default() += 1;
                }
                if mip == 0 && lo > 0 {
                    *h.entry("info_mipnone_minlod_gt0_immediate").or_default() += 1;
                }
                force.push(w[0] & 0x8000 != 0);
            }
            let any_force = force.iter().any(|&f| f);
            if force.len() > 1 && force.iter().any(|&f| f != force[0]) {
                *h.entry("3716_mixed_force_phi_new_refusal").or_default() += 1;
            }
            if any_force {
                *h.entry("3716_force_unnormalized_immediate").or_default() += 1;
                if !unorm {
                    *h.entry("3716_force_without_inst_unorm").or_default() += 1;
                }
            }
            if matches!(name, "image_sample_d" | "image_sample_d_cl") && (unorm || any_force) {
                *h.entry("3716_unnormalized_sample_d").or_default() += 1;
            }
        }
    }
    Some(One {
        stage: native.stage,
        tracked,
        hits: h.into_iter().collect(),
        names,
    })
}

/// The translation options of a run with `shared/play.sh`'s defaults under
/// Wine (D3DMetal, 32-lane waves), for [`halves_scan`]; `hash` names the
/// container (its file name) for the per-program lists.
fn run_options(hash: &str) -> crate::emit::Options {
    const WHOLE_WAVE_LDS: [&str; 7] = [
        "03e3e26783a5799b",
        "fd8393c7f4e0e3da",
        "7168dd781ca7efb9",
        "d2b169b82f67ec5b",
        "edb8e66237fc38e6",
        "049459e0c78e0d50",
        "11276d0c8bbe180a",
    ];
    crate::emit::Options {
        view_marks: true,
        atomic_locks: true,
        atomic_lock_rounds: true,
        bias_as_gradients: true,
        host_wave32: true,
        narrow_waves: true,
        halves_local: true,
        halves_shared_lds: true,
        early_depth: true,
        atomic_lock_helpers: true,
        atomic_lock_keys: true,
        halves_exchange: true,
        uav_size_level0: hash == "07f451a14b13fecb",
        halves_walk: true,
        wide_loads: true,
        lds_rounds: true,
        descriptor_as_data: true,
        halves_whole_wave: true,
        halves_whole_wave_no_lds: !WHOLE_WAVE_LDS.contains(&hash),
        ..Default::default()
    }
}

/// How a translation with one switch on compares with the run's.
fn compare(
    base: &Result<crate::emit::HostShader, crate::ShaderError>,
    with: &Result<crate::emit::HostShader, crate::ShaderError>,
) -> &'static str {
    match (base, with) {
        (Ok(a), Ok(b)) if a.dxil == b.dxil => "same",
        (Ok(_), Ok(_)) => "changed",
        (Ok(_), Err(_)) => "now_refused",
        (Err(_), Ok(_)) => "now_translated",
        (Err(a), Err(b)) if a.to_string() == b.to_string() => "same",
        (Err(_), Err(_)) => "refused_otherwise",
    }
}

/// trustno1 #2389 (`Options::halves_uniform_strict`) and #2421
/// (`lower::uav_order`) over the recorded wave64 compute programs: which
/// translations the strict analysis changes, and which programs have the
/// UAV order pattern (barriers that would order it, divergent sites no
/// barrier can). One line per program with either to `CAPTURE_SCAN_OUT`.
/// Usage as [`capture_scan`], with `capture_scan::halves_scan`.
#[test]
#[ignore]
fn halves_scan() {
    let Ok(dir) = std::env::var("CAPTURE_SCAN_DIR") else {
        return;
    };
    let out = std::env::var("CAPTURE_SCAN_OUT").unwrap();
    let mut per = std::fs::File::create(&out).unwrap();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
        .collect();
    files.sort();
    let mut tally = BTreeMap::<String, usize>::new();
    let mut add = |what: String| *tally.entry(what).or_default() += 1;
    for path in &files {
        let hash = path.file_stem().unwrap().to_string_lossy().to_string();
        let bytes = std::fs::read(path).unwrap();
        let wave64_cs = || {
            let c = crate::dxbc::Container::parse(&bytes).ok()?;
            let dxil = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC))?;
            let native = crate::native_programs(dxil.data).ok()?.into_iter().find(|p| {
                matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms)
            })?;
            match native.io {
                crate::native::StageIo::Cs(cs) if native.wave64 => {
                    Some(cs.threads.iter().product::<u32>())
                }
                _ => None,
            }
        };
        let Some(threads) = wave64_cs() else {
            continue;
        };
        add(format!("wave64 compute, groups over 32: {}", threads > 32));
        let run = run_options(&hash);
        let r = catch_unwind(AssertUnwindSafe(|| {
            let _ = crate::emit::halves_order_sites();
            let base = crate::emit::translate_with(&bytes, run);
            let order = crate::emit::halves_order_sites();
            let strict = crate::emit::translate_with(
                &bytes,
                crate::emit::Options {
                    halves_uniform_strict: true,
                    ..run
                },
            );
            let ordered = crate::emit::translate_with(
                &bytes,
                crate::emit::Options {
                    halves_order: true,
                    ..run
                },
            );
            (base.is_ok(), order, compare(&base, &strict), compare(&base, &ordered))
        }));
        let Ok((translated, order, strict, ordered)) = r else {
            add("panicked".into());
            continue;
        };
        add(format!("translated: {translated}"));
        add(format!("#2389 strict: {strict}"));
        add(format!("#2421 HALVES_ORDER=1: {ordered}"));
        let mut line = Vec::new();
        if strict != "same" {
            line.push(format!("strict={strict}"));
        }
        if let Some([barriers, unordered]) = order {
            add(format!("#2421 pattern (translated: {translated})"));
            if barriers > 0 {
                add("#2421 with barriers".into());
            }
            if unordered > 0 {
                add("#2421 with unordered sites".into());
            }
            line.push(format!("order barriers={barriers} unordered={unordered} ordered={ordered}"));
        }
        if !line.is_empty() {
            writeln!(per, "{hash} threads={threads} translated={translated} {}", line.join(" ")).unwrap();
        }
    }
    println!("containers {}", files.len());
    for (what, n) in &tally {
        println!("{what}: {n}");
    }
}
