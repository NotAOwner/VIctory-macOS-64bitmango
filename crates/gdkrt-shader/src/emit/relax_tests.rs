//! Console float rules left to the host's (`Options::relax`, `Relax`,
//! `RELAX_FLOAT`; from 64bitMango d0fa75e5). The translation tests
//! show that each kind leaves out the instructions of its own rule and no
//! others (64bitMango's test, on this line's programs); the model, with the
//! host's choices left open as in `fast_math_tests`, bounds what a relaxed
//! result can differ by. Not exact, unlike `fast_math` and `fast_flush`.

use super::Relax;
use super::fast_math_tests::{
    EXP, HOSTS, Host, MAGNITUDE, S_ENDPGM, V_MAX_F32, V_MIN_F32, V_MUL_LEGACY_F32, edges, ftz,
    is_nan, legacy_mul, lowered, max_min, vg, vop2,
};
use super::lower::Mac;
use crate::gfx10;

// ---- translations ----

/// `v_med3_f32 v0, v1, v2, v3`.
const MED3: [u32; 2] = [0xD557_0000, 0x101 | 0x102 << 9 | 0x103 << 18];
/// `v_cvt_flr_i32_f32 v0, v1`.
const CVT_FLR: u32 = 0x7E00_1B01;
/// `v_mul_f32 v0, v1, v2 mul:2`: the output modifier.
const MUL_TIMES_2: [u32; 2] = [0xD508_0000, 0x101 | 0x102 << 9 | 1 << 27];

const NONE: Relax = Relax::EXACT;

fn kinds() -> [(&'static str, Relax); 5] {
    [
        ("denormals", Relax { denormals: true, ..NONE }),
        ("signed_zeros", Relax { signed_zeros: true, ..NONE }),
        ("legacy_mul", Relax { legacy_mul: true, ..NONE }),
        ("legacy_mul_nan", Relax { legacy_mul_nan: true, ..NONE }),
        ("nan", Relax { nan: true, ..NONE }),
    ]
}

fn relaxed(relax: Relax) -> Mac {
    Mac { relax, ..Mac::default() }
}

#[test]
fn the_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text(&MED3), "v_med3_f32 v0, v1, v2, v3");
    assert_eq!(text(&[CVT_FLR]), "v_cvt_flr_i32_f32 v0, v1");
    assert_eq!(text(&MUL_TIMES_2), "v_mul_f32 v0, v1, v2 mul:2");
    assert_eq!(text(&[vop2(V_MAX_F32, 0, vg(2), 1)]), "v_max_f32 v0, v2, v1");
}

/// Each kind leaves out the instructions of its own rule and no others: a
/// program with the operation is shorter under the kinds named, the same
/// module under the rest.
#[test]
fn relaxed_float_rules_leave_out_their_instructions_only() {
    let cases: [(&str, Vec<u32>, &[&str]); 6] = [
        ("v_max_f32", vec![vop2(V_MAX_F32, 0, vg(2), 1)], &["denormals", "signed_zeros"]),
        ("v_min_f32", vec![vop2(V_MIN_F32, 0, vg(2), 1)], &["denormals", "signed_zeros"]),
        ("v_mul_legacy_f32", vec![vop2(V_MUL_LEGACY_F32, 0, vg(2), 1)], &["legacy_mul", "legacy_mul_nan"]),
        ("v_med3_f32", MED3.to_vec(), &["denormals", "signed_zeros", "nan"]),
        ("v_cvt_flr_i32_f32", vec![CVT_FLR], &["denormals", "nan"]),
        ("v_mul_f32 mul:2", MUL_TIMES_2.to_vec(), &["denormals"]),
    ];
    for (name, body, shorter) in cases {
        let exact = lowered(&body, Mac::default());
        assert_eq!(lowered(&body, relaxed(NONE)).dxil, exact.dxil, "{name}: nothing relaxed");
        for (kind, relax) in kinds() {
            let made = lowered(&body, relaxed(relax));
            let (was, is) = (exact.shape.instructions, made.shape.instructions);
            if shorter.contains(&kind) {
                assert!(is < was, "{name} under {kind}: {was} -> {is}");
            } else {
                assert!(made.dxil == exact.dxil, "{name} changed under {kind}");
            }
        }
    }
}

/// The plain legacy multiply takes precedence over the one that keeps NaNs
/// out, and every kind together leaves out at least what each does.
#[test]
fn the_kinds_add_up() {
    let body = [vop2(V_MUL_LEGACY_F32, 0, vg(2), 1)];
    let plain = lowered(&body, relaxed(Relax { legacy_mul: true, ..NONE }));
    let both = lowered(&body, relaxed(Relax { legacy_mul: true, legacy_mul_nan: true, ..NONE }));
    assert_eq!(plain.dxil, both.dxil);
    let all = Relax { denormals: true, signed_zeros: true, legacy_mul: true, legacy_mul_nan: true, nan: true };
    for body in [MED3.to_vec(), vec![vop2(V_MAX_F32, 0, vg(2), 1)], MUL_TIMES_2.to_vec()] {
        let every = lowered(&body, relaxed(all)).shape.instructions;
        for (kind, relax) in kinds() {
            let one = lowered(&body, relaxed(relax)).shape.instructions;
            assert!(every <= one, "{kind}: {every} against {one}");
        }
        // With the exact shortcuts as well: no more than without them.
        let fast = Mac { fast_math: true, fast_flush: true, ..relaxed(all) };
        assert!(lowered(&body, fast).shape.instructions <= every);
    }
}

// ---- the model ----

/// `Lower::max_min` under `relax`: the flush left out with `denormals`, the
/// fix-up for two zeros with `signed_zeros`.
fn relaxed_max_min(h: Host, max: bool, a: u32, b: u32, relax: Relax) -> u32 {
    let (a, b) = if relax.denormals { (a, b) } else { (ftz(a), ftz(b)) };
    let r = h.max_min(max, a, b);
    if !relax.signed_zeros && (a | b) & MAGNITUDE == 0 {
        if max { a & b } else { a | b }
    } else {
        r
    }
}

/// `Lower::legacy_mul` under `legacy_mul_nan`.
fn legacy_mul_nan(h: Host, a: u32, b: u32) -> u32 {
    let m = h.mul(a, b);
    if is_nan(m) || m & MAGNITUDE == 0 { 0 } else { m }
}

/// With `signed_zeros` a minimum or maximum differs from the console's only
/// in the sign of a zero; with `denormals` (alone or with it) only where
/// both results are a zero or a denormal. On every host the model has.
#[test]
fn relaxed_minimum_and_maximum_differ_only_among_zeros_and_denormals() {
    let zeros = Relax { signed_zeros: true, ..NONE };
    let denormals = Relax { denormals: true, ..NONE };
    let safe = Relax { denormals: true, signed_zeros: true, ..NONE };
    let mut differ = [0usize; 3];
    for h in HOSTS {
        for max in [false, true] {
            for &a in &edges() {
                for &b in &edges() {
                    let exact = max_min(h, max, a, b);
                    let r = relaxed_max_min(h, max, a, b, zeros);
                    assert!(
                        r == exact || (r | exact) & MAGNITUDE == 0,
                        "{h:?} max={max} {a:#x} {b:#x}: {exact:#x} against {r:#x}"
                    );
                    differ[0] += usize::from(r != exact);
                    for (n, relax) in [(1, denormals), (2, safe)] {
                        let r = relaxed_max_min(h, max, a, b, relax);
                        assert!(
                            r == exact || (r | exact) & EXP == 0,
                            "{h:?} max={max} {a:#x} {b:#x} {relax:?}: {exact:#x} against {r:#x}"
                        );
                        differ[n] += usize::from(r != exact);
                    }
                }
            }
        }
    }
    // The kinds are no shortcuts: each does differ somewhere.
    assert!(differ.iter().all(|&n| n > 0), "{differ:?}");
}

/// The legacy multiply that keeps NaNs out makes none, is the console's
/// wherever that is a number other than zero, and is +0 where the console's
/// is a zero unless an operand is a denormal (which then counts as the
/// number it is).
#[test]
fn the_relaxed_legacy_multiply_makes_no_nan() {
    let denormal = |x: u32| x & EXP == 0 && x & MAGNITUDE != 0;
    let mut differ = 0usize;
    for h in HOSTS {
        for &a in &edges() {
            for &b in &edges() {
                let (exact, r) = (legacy_mul(h, a, b), legacy_mul_nan(h, a, b));
                assert!(!is_nan(r), "{h:?} {a:#x} {b:#x}: {r:#x}");
                if !is_nan(exact) && exact & MAGNITUDE != 0 {
                    assert_eq!(r, exact, "{h:?} {a:#x} {b:#x}");
                } else if !is_nan(exact) && !denormal(a) && !denormal(b) {
                    assert_eq!(r, 0, "{h:?} {a:#x} {b:#x}: {exact:#x}");
                }
                differ += usize::from(r != exact);
            }
        }
    }
    assert!(differ > 0);
}
