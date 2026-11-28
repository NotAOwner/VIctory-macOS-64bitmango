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
