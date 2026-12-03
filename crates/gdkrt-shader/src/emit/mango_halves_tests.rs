//! 64bitMango's wave64 cases through this line's translator: the test
//! programs of its halves (`emit/lower.rs` tests of 8c63a75e, cf3bf027,
//! 734af2b5, 8b6fce1f, dff433b0, 72614cf6, f03490d3, 7a32c8ed and 99fcea86),
//! of the other port's cases it took (`halves_tests.rs`), of its wave walk
//! (`walk_tests.rs`, 76126b17) and of 24b3a05d (first-lane reads with only
//! the upper half live, thread ids in halves), made here as `emit` makes any
//! program.
//!
//! The two lines run a console wave64 in 32-lane host waves by different
//! designs. There: one form under `narrow_waves`, the halves meeting where
//! the threads that have not ended are, skips no lane sees left out, a
//! skip one wave takes sunk below its block, per-lane branches taken by the
//! whole wave; a program whose halves cannot meet keeps `WaveSize(64)`.
//! Here: `lower::halves` with the hand-overs of `lower::exchange`, the
//! blocks a group runs together (`lower::together`), `emit::walk` and
//! `emit::lockstep`; a program that is not made exact is refused, or with
//! `HALVES_LOCAL=1` answered by each half alone. So the question
//! each case asks of this line is whether it is made exact: translated with
//! no half answering alone (`exact`: the launcher's switches without
//! half-local reads and unsynced LDS).
//!
//! What 64bitMango makes of each case was taken by running these programs
//! through its `translate_program` (main f10fdbd6, `narrow_waves`):
//! [`WIDE_THERE`] names the ones it keeps at `WaveSize(64)`, every other
//! runs in halves there. [`NOT_EXACT_HERE`] names the ones this line does
//! not make exact. Two programs run in halves there and are not exact here,
//! both in groups of several console waves ([`ONLY_THERE`]):
//!
//! * a wave sum under a branch each wave decides by a count of its own
//!   (f03490d3's sunk skip: there every lane runs the block and a lane
//!   whose wave skips leaves by the skip's own edge; here the group does
//!   not run the block together, and `emit::lockstep` opens only skips on
//!   EXEC that hold at most one console wave);
//! * a count in an `if` whose code hands a scalar back as it was through
//!   copies (dff433b0: there the skip is left out; here `ir::walk` leaves
//!   out no skip whose join merges a scalar the region wrote, copies not
//!   followed).
//!
//! One runs in halves here and not there: a group that is not whole console
//! waves (96 threads). Where neither is exact the two differ in what runs:
//! there `WaveSize(64)`, which a host of 32-lane waves does not run; here
//! each half's own answer with half-local reads, a refusal without.
//!
//! Translation only: what the lanes compute is checked there on the
//! hardware device (D3DMetal), for its own forms.

use super::Options;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{dxbc, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

// ---- the lowering's cases (mango `emit/lower.rs`, tests) ----

const V_LSHLREV_V1_2_V0: u32 = 0x3402_0082; // v_lshlrev_b32 v1, 2, v0
const DS_WRITE_V1_V0: [u32; 2] = [0xD834_0000, 0x0000_0001]; // ds_write_b32 v1, v0
const DS_READ_V2_V1_4: [u32; 2] = [0xD8D8_0004, 0x0200_0001]; // ds_read_b32 v2, v1 offset:4
const RESTORE_EXEC: u32 = 0xBEFE_0400; // s_mov_b64 exec, s[0:1]
const V_AND_V1_1_V0: u32 = 0x3602_0081; // v_and_b32 v1, 1, v0
const CMP_S0_V1_EQ_0: [u32; 2] = [0xD4C2_0000, 0x0002_0280]; // v_cmp_eq_u32 s[0:1], 0, v1
const CMP_S0_V0_EQ_0: [u32; 2] = [0xD4C2_0000, 0x0002_0080]; // v_cmp_eq_u32 s[0:1], 0, v0
const BCNT_S0: u32 = 0xBE80_1000; // s_bcnt1_i32_b64 s0, s[0:1]
const AND_SAVEEXEC_S2_S0: u32 = 0xBE82_2400; // s_and_saveexec_b64 s[2:3], s[0:1]
const RESTORE_EXEC_S2: u32 = 0xBEFE_0402; // s_mov_b64 exec, s[2:3]
const V_MOV_V2_S0: u32 = 0x7E04_0200; // v_mov_b32 v2, s0
const V_MOV_V2_S12: u32 = 0x7E04_020C; // v_mov_b32 v2, s12
const V_MOV_V3_S1: u32 = 0x7E06_0201; // v_mov_b32 v3, s1
const V_MOV_V16_V0: u32 = 0x7E20_0300; // v_mov_b32 v16, v0
const READFIRST_S0_V0: u32 = 0x7E00_0500; // v_readfirstlane_b32 s0, v0
const READFIRST_S0_V3: u32 = 0x7E00_0503; // v_readfirstlane_b32 s0, v3
const QUAD_PERM_V2_V0: [u32; 2] = [0x7E04_02FA, 0xFF0C_B100]; // v_mov_b32 v2, v0 quad_perm:[1,0,3,2]
const DS_WRITE_V1_V2: [u32; 2] = [0xD834_0000, 0x0000_0201]; // ds_write_b32 v1, v2
const DS_WRITE_V1_V3: [u32; 2] = [0xD834_0000, 0x0000_0301]; // ds_write_b32 v1, v3
const WAVE_SUM_V16_S12: [u32; 18] = [
    0xBE80_25C1, // s_or_saveexec_b64 s[0:1], -1
    0xD501_0002,
    0x0002_2080, // v_cndmask_b32 v2, 0, v16, s[0:1]
    0x4A04_04E9,
    0xDE54_C102, // v_add_nc_u32 v2, v2, v2 dpp8:[1,0,3,2,5,4,7,6]
    0x4A04_04E9,
    0x9360_1202, // v_add_nc_u32 v2, v2, v2 dpp8:[2,2,0,0,6,6,4,4]
    0x4A04_04E9,
    0x0009_2402, // v_add_nc_u32 v2, v2, v2 dpp8:[4,4,4,4,0,0,0,0]
    0x4A04_04FA,
    0xFF09_4002, // v_add_nc_u32 v2, v2, v2 row_mirror bound_ctrl:1
    0xD778_0003,
    0x0201_0102, // v_permlanex16_b32 v3, v2, 0, 0
    0x4A04_0503, // v_add_nc_u32 v2, v3, v2
    0xD760_0002,
    0x0001_4102, // v_readlane_b32 s2, v2, 32
    0x4A04_0402, // v_add_nc_u32 v2, s2, v2
    0xD760_000C, // v_readlane_b32 s12, v2, 0
];
const WAVE_PREFIX_V16_V3: [u32; 28] = [
    0xBE8A_25C1, // s_or_saveexec_b64 s[10:11], -1
    0xD501_0002,
    0x002A_2080, // v_cndmask_b32 v2, 0, v16, s[10:11]
    0x7E06_0302, // v_mov_b32 v3, v2
    0x4A06_06FA,
    0xFF09_1103, // v_add_nc_u32 v3, v3, v3 row_shr:1 bound_ctrl:1
    0x4A06_06FA,
    0xFF01_1203, // v_add_nc_u32 v3, v3, v3 row_shr:2
    0x4A06_06FA,
    0xFF01_1403, // v_add_nc_u32 v3, v3, v3 row_shr:4
    0x4A06_06FA,
    0xFF01_1803, // v_add_nc_u32 v3, v3, v3 row_shr:8
    0xBEFE_03FF,
    0xFFFF_0000, // s_mov_b32 exec_lo, 0xffff0000
    0xBEFF_03FF,
    0xFFFF_0000, // s_mov_b32 exec_hi, 0xffff0000
    0xD778_4804,
    0x0305_8303, // v_permlanex16_b32 v4, v3, -1, -1 fi:1
    0x4A06_0704, // v_add_nc_u32 v3, v4, v3
    0xD760_000D,
    0x0001_3F03, // v_readlane_b32 s13, v3, 31
    0xBEFE_0380, // s_mov_b32 exec_lo, 0
    0xBEFF_03C1, // s_mov_b32 exec_hi, -1
    0x4A06_060D, // v_add_nc_u32 v3, s13, v3
    0xBEFE_03C1, // s_mov_b32 exec_lo, -1
    0xBEFF_03C1, // s_mov_b32 exec_hi, -1
    0x4C06_0503, // v_sub_nc_u32 v3, v3, v2
    0xBEFE_040A, // s_mov_b64 exec, s[10:11]
];

const fn skip(words: u32) -> u32 {
    0xBF88_0000 | words
}

type LCase = (&'static str, Vec<u32>, [u32; 3]);

fn lower_cases() -> Vec<LCase> {
    let mut out: Vec<LCase> = Vec::new();
    let row = |n: u32| [n, 1, 1];

    // quad_permutes_stay_in_a_half
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(QUAD_PERM_V2_V0);
    w.extend(DS_WRITE_V1_V2);
    w.push(S_ENDPGM);
    out.push(("quad permute, 64", w.clone(), row(64)));
    out.push(("quad permute, 256", w.clone(), row(256)));
    out.push(("quad permute, 96", w, row(96)));

    // a_mask_read_as_a_number_is_exchanged_where_every_lane_runs
    let mut w = vec![V_LSHLREV_V1_2_V0, 0x3604_0081];
    w.extend([0xD4C2_0000, 0x0002_0480]);
    w.extend([BCNT_S0, V_MOV_V2_S0]);
    w.extend(DS_WRITE_V1_V2);
    w.push(S_ENDPGM);
    out.push(("mask as number, every lane, 64", w.clone(), row(64)));
    out.push(("mask as number, every lane, 32", w, row(32)));

    // a_mask_made_in_a_lane_branch_keeps_the_console_wave
    let mut w = vec![V_LSHLREV_V1_2_V0, V_AND_V1_1_V0];
    w.extend(CMP_S0_V1_EQ_0);
    w.extend([AND_SAVEEXEC_S2_S0, skip(7)]);
    w.extend([0x3604_0082]);
    w.extend([0xD4C2_0000, 0x0002_0480]);
    w.extend([BCNT_S0, V_MOV_V2_S0]);
    w.extend(DS_WRITE_V1_V2);
    let join = w.len();
    w.push(RESTORE_EXEC_S2);
    w.extend(DS_WRITE_V1_V0);
    w.push(S_ENDPGM);
    out.push(("mask in a lane branch, others go on, 64", w.clone(), row(64)));
    out.push(("mask in a lane branch, others go on, 256", w.clone(), row(256)));
    w.truncate(join);
    w.push(S_ENDPGM);
    out.push(("mask after `if (id&1) return`, 64", w.clone(), row(64)));
    out.push(("mask after `if (id&1) return`, 256", w, row(256)));

    // the_halves_of_several_waves_meet_where_the_group_goes_one_way
    let program = |first: u32, cmp: u32| {
        let mut w = vec![V_LSHLREV_V1_2_V0, 0x3604_0081, first, cmp];
        w.push(0xBF84_0006);
        w.extend([0xD4C2_0000, 0x0002_0480]);
        w.extend([BCNT_S0, V_MOV_V2_S0]);
        w.extend(DS_WRITE_V1_V2);
        w.extend(QUAD_PERM_V2_V0);
        w.extend(DS_WRITE_V1_V2);
        w.push(S_ENDPGM);
        w
    };
    let w = program(0xBE8A_0380, 0xBF07_800A);
    out.push(("count under a group branch, 256", w.clone(), row(256)));
    out.push(("count under a group branch, 64", w, row(64)));
    let w = program(READFIRST_S0_V0, 0xBF07_8000);
    out.push(("count under a wave's own branch, 64", w.clone(), row(64)));
    out.push(("count under a wave's own branch, 256", w, row(256)));

    // the_first_lane_of_a_wave_runs_its_block_alone
    let first_lane_block = |test: u32| {
        let mut w = vec![
            V_LSHLREV_V1_2_V0,
            0xD765_0002,
            0x0001_00C1,
            0xBE88_147E,
            0xD766_0003,
            0x0002_04C1,
            0x7E04_0280,
            0xBE86_047E,
            test,
            skip(3),
            0x7E04_0300,
            0x7E08_0502,
            0x7E04_0204,
            0xBEFE_0406,
            0x7E08_0502,
            0x7E04_0204,
        ];
        w.extend(DS_WRITE_V1_V2);
        w.push(S_ENDPGM);
        w
    };
    let w = first_lane_block(0x7D24_0608);
    out.push(("once-per-wave block, 64", w.clone(), row(64)));
    out.push(("once-per-wave block, 256", w, row(256)));

    // the_first_lane_left_is_found_in_either_half
    let mut w = vec![V_LSHLREV_V1_2_V0, V_AND_V1_1_V0];
    w.extend(CMP_S0_V1_EQ_0);
    w.extend([AND_SAVEEXEC_S2_S0, skip(8)]);
    w.extend(QUAD_PERM_V2_V0);
    w.extend(DS_WRITE_V1_V2);
    w.extend([READFIRST_S0_V0, V_MOV_V2_S0]);
    w.extend(DS_WRITE_V1_V2);
    w.push(S_ENDPGM);
    out.push(("first lane left after a return, 64", w.clone(), row(64)));
    out.push(("first lane left after a return, 256", w, row(256)));

    // a_wave_sum_is_the_sum_of_the_halves
    let mut w = vec![V_LSHLREV_V1_2_V0, V_MOV_V16_V0];
    w.extend(WAVE_SUM_V16_S12);
    w.extend([0x0001_0102, RESTORE_EXEC, V_MOV_V2_S12]);
    w.extend(DS_WRITE_V1_V2);
    w.push(S_ENDPGM);
    out.push(("wave sum, 64", w.clone(), row(64)));
    out.push(("wave sum, 16", w, row(16)));

    // the_halves_of_one_wave_meet_in_a_uniform_loop
    let mut w = vec![V_LSHLREV_V1_2_V0, V_MOV_V16_V0, 0xBE8A_0380];
    w.extend(WAVE_SUM_V16_S12);
    w.extend([0x0001_0102, RESTORE_EXEC, V_MOV_V2_S12]);
    w.extend(DS_WRITE_V1_V2);
    w.extend([0x810A_810A, 0xBF06_820A, 0xBF84_FFE6, S_ENDPGM]);
    out.push(("wave sum in a counted loop, 64", w.clone(), row(64)));
    out.push(("wave sum in a counted loop, 128", w.clone(), row(128)));
    let at = w.len() - 3;
    w[at] = 0xBF06_090A;
    w.insert(2, 0x7E12_0500);
    w.pop();
    w.extend(DS_WRITE_V1_V0);
    w.push(S_ENDPGM);
    out.push(("wave sum in a loop a wave counts for itself, 64", w.clone(), row(64)));
    out.push(("wave sum in a loop a wave counts for itself, 128", w, row(128)));

    // a_count_the_group_shares_is_one_all_waves_join_alike
    let mut w = vec![V_LSHLREV_V1_2_V0, V_AND_V1_1_V0];
    w.extend(CMP_S0_V1_EQ_0);
    w.extend([AND_SAVEEXEC_S2_S0, skip(12)]);
    w.extend([0xBE85_0380, 0x8F00_0581, 0x3606_0000, 0xD4C5_0000, 0x0002_0680, BCNT_S0, V_MOV_V2_S0]);
    w.extend(DS_WRITE_V1_V2);
    w.extend([0x8105_8105, 0xBF06_9905, 0xBF84_FFF5, S_ENDPGM]);
    out.push(("25 counts in a loop after a return, 64", w.clone(), row(64)));
    out.push(("25 counts in a loop after a return, 1024", w, row(1024)));
    let mut w = vec![V_LSHLREV_V1_2_V0, 0xBE85_0380, READFIRST_S0_V0];
    w.extend([
        0xBF07_8000,
        0xBF84_0001,
        0xBE85_0381,
        0x8F00_0581,
        0x3606_0000,
        0xD4C5_0000,
        0x0002_0680,
        BCNT_S0,
        V_MOV_V2_S0,
    ]);
    w.extend(DS_WRITE_V1_V2);
    w.extend([0x8105_8105, 0xBF06_9905, 0xBF84_FFF5]);
    w.extend(DS_WRITE_V1_V0);
    w.push(S_ENDPGM);
    out.push(("counts in a loop from a wave's own start, 64", w.clone(), row(64)));
    out.push(("counts in a loop from a wave's own start, 1024", w, row(1024)));

    // a_skip_of_wave_operations_one_wave_takes_is_sunk_below_them
    let program = |write: bool| {
        let mut w = vec![V_LSHLREV_V1_2_V0, V_MOV_V16_V0, 0x3604_0081];
        w.extend([0xD4C2_0000, 0x0002_0480]);
        w.extend([BCNT_S0, 0x7E04_0280]);
        w.push(0xBF84_0015 + 2 * u32::from(write));
        w.extend(WAVE_SUM_V16_S12);
        w.extend([0x0001_0102, RESTORE_EXEC, V_MOV_V2_S12]);
        if write {
            w.extend(DS_WRITE_V1_V0);
        }
        w.extend(DS_WRITE_V1_V2);
        w.push(S_ENDPGM);
        w
    };
    out.push(("wave sum under a wave's own skip, 256", program(false), row(256)));
    out.push(("wave sum under a wave's own skip, 64", program(false), row(64)));
    out.push(("wave sum and a store under a wave's own skip, 64", program(true), row(64)));
    out.push(("wave sum and a store under a wave's own skip, 256", program(true), row(256)));

    // the_thread_whose_flat_id_is_zero_runs_alone
    let program = |first: [u32; 2]| {
        let mut w = first.to_vec();
        w.extend([0xD4C2_0000, 0x0002_0480]);
        w.extend(QUAD_PERM_V2_V0);
        w.extend([AND_SAVEEXEC_S2_S0, skip(2), READFIRST_S0_V0, V_MOV_V2_S0]);
        w.extend([RESTORE_EXEC_S2, 0x3406_0082]);
        w.extend([0xD834_0000, 0x0000_0203, S_ENDPGM]);
        w
    };
    const FLAT: [u32; 2] = [0xD746_0002, 0x0401_0701];
    out.push(("first lane where flat id (y*8+x) is 0, 8x8", program(FLAT), [8, 8, 1]));
    out.push(("first lane where flat id (y*8+x) is 0, 8x16", program(FLAT), [8, 16, 1]));
    out.push(("first lane where v1*8+v0 is 0, 64x1", program(FLAT), row(64)));

    // lanes_that_end_early_leave_the_rest_to_meet
    let mut w = vec![V_LSHLREV_V1_2_V0, 0x3604_0081];
    w.extend([0xD4C2_0000, 0x0002_0480]);
    w.extend([AND_SAVEEXEC_S2_S0, skip(4)]);
    w.extend(DS_WRITE_V1_V0);
    w.extend(DS_READ_V2_V1_4);
    w.push(S_ENDPGM);
    out.push(("LDS write then read after a return, 64", w, row(64)));
    let mut w = vec![V_LSHLREV_V1_2_V0, V_MOV_V16_V0, 0x3604_0081];
    w.extend([0xD4C2_0000, 0x0002_0480]);
    w.extend([AND_SAVEEXEC_S2_S0, skip(23)]);
    w.extend(WAVE_SUM_V16_S12);
    w.extend([0x0001_0102, RESTORE_EXEC, V_MOV_V2_S12]);
    w.extend(DS_WRITE_V1_V2);
    w.push(S_ENDPGM);
    out.push(("wave sum after a return, 64", w.clone(), row(64)));
    out.push(("wave sum after a return, 256", w, row(256)));
    let mut w = vec![V_LSHLREV_V1_2_V0, 0x3604_0081];
    w.extend([0xD4C2_0000, 0x0002_0480]);
    w.extend([AND_SAVEEXEC_S2_S0, skip(6), 0x7E04_0300]);
    w.extend([0xD760_0002, 0x0001_4102, 0x7E04_0202]);
    w.extend(DS_WRITE_V1_V2);
    w.push(S_ENDPGM);
    out.push(("lane 32 read after a return, 64", w, row(64)));

    // the_first_lane_of_a_mask_is_read_by_the_halves_that_hold_it
    let program = |mask: u32, skip_to_end: bool| {
        let mut w = vec![V_LSHLREV_V1_2_V0, 0x3604_0081];
        w.extend([0xD4C2_0000, 0x0002_0480]);
        w.push(AND_SAVEEXEC_S2_S0);
        if skip_to_end {
            w.push(skip(7));
        }
        w.extend([0x8780_7E02, 0xBE88_1400 | mask, 0xD760_0004, 0x0000_1100, 0x7E04_0204]);
        w.extend(DS_WRITE_V1_V2);
        w.push(S_ENDPGM);
        w
    };
    out.push(("readlane at ff1 of the lanes left, after a return, 64", program(0, true), row(64)));
    out.push(("readlane at ff1 of the lanes left, after a return, 256", program(0, true), row(256)));
    out.push(("readlane at ff1 of the lanes begun with, after a return, 64", program(2, true), row(64)));
    out.push(("readlane at ff1 of a mask, lanes still there, 64", program(0, false), row(64)));

    // a_far_jump_to_the_end_ends_the_lanes_too
    let mut w = vec![V_LSHLREV_V1_2_V0, V_AND_V1_1_V0];
    w.extend(CMP_S0_V1_EQ_0);
    w.extend([
        AND_SAVEEXEC_S2_S0,
        0xBF89_0005,
        0xBE88_1F00,
        0x8008_FF08,
        44,
        0x8209_8009,
        0xBE80_2008,
        0x3604_0082,
    ]);
    w.extend([0xD4C2_0000, 0x0002_0480]);
    w.extend([BCNT_S0, V_MOV_V2_S0]);
    w.extend(DS_WRITE_V1_V2);
    w.push(S_ENDPGM);
    out.push(("mask after a far jump to the end, 64", w.clone(), row(64)));
    out.push(("mask after a far jump to the end, 256", w, row(256)));

    // a_wave_prefix_sum_takes_the_lower_halfs_total
    let mut w = vec![V_LSHLREV_V1_2_V0, V_MOV_V16_V0];
    w.extend(WAVE_PREFIX_V16_V3);
    w.extend(DS_WRITE_V1_V3);
    w.push(S_ENDPGM);
    out.push(("wave prefix sum, 64", w, row(64)));

    // a_wave_sum_in_a_lane_branch_keeps_the_console_wave
    let mut w = vec![V_LSHLREV_V1_2_V0, V_MOV_V16_V0, V_AND_V1_1_V0];
    w.extend(CMP_S0_V1_EQ_0);
    w.extend([AND_SAVEEXEC_S2_S0, skip(23)]);
    w.extend(WAVE_SUM_V16_S12);
    w.extend([0x0001_0102, RESTORE_EXEC, V_MOV_V2_S12]);
    w.extend(DS_WRITE_V1_V2);
    w.extend([RESTORE_EXEC_S2, S_ENDPGM]);
    out.push(("wave sum in a lane branch, 64", w, row(64)));

    // a_wave_sum_one_thread_takes_alone_needs_no_exchange
    let mut w = vec![V_LSHLREV_V1_2_V0, V_MOV_V16_V0];
    w.extend(CMP_S0_V0_EQ_0);
    w.extend([AND_SAVEEXEC_S2_S0, skip(23)]);
    w.extend(WAVE_SUM_V16_S12);
    w.extend([0x0001_0102, RESTORE_EXEC, V_MOV_V2_S12]);
    w.extend(DS_WRITE_V1_V2);
    w.extend([RESTORE_EXEC_S2, S_ENDPGM]);
    out.push(("wave sum only thread 0 takes, 64", w, row(64)));

    // the_first_lane_is_the_lower_halfs
    let mut w = vec![V_LSHLREV_V1_2_V0, READFIRST_S0_V0, V_MOV_V2_S0];
    w.extend(DS_WRITE_V1_V2);
    w.extend(QUAD_PERM_V2_V0);
    w.push(S_ENDPGM);
    out.push(("first lane, every lane, 64", w, row(64)));
    let mut w = vec![V_LSHLREV_V1_2_V0, V_MOV_V3_S1, READFIRST_S0_V3, V_MOV_V2_S0];
    w.extend(QUAD_PERM_V2_V0);
    w.extend(DS_WRITE_V1_V2);
    w.push(S_ENDPGM);
    out.push(("first lane of a value of SGPRs, 64", w, row(64)));
    let mut w = vec![V_LSHLREV_V1_2_V0, V_AND_V1_1_V0];
    w.extend(CMP_S0_V1_EQ_0);
    w.extend([AND_SAVEEXEC_S2_S0, skip(8)]);
    w.extend(QUAD_PERM_V2_V0);
    w.extend(DS_WRITE_V1_V2);
    w.extend([READFIRST_S0_V0, V_MOV_V2_S0]);
    w.extend(DS_WRITE_V1_V2);
    w.extend([RESTORE_EXEC_S2, S_ENDPGM]);
    out.push(("first lane in a lane branch, 64", w, row(64)));

    // skips_no_lane_sees_are_found: allocation
    let allocation = |skip1: u32, first: u32| {
        let mut w = vec![
            V_LSHLREV_V1_2_V0,
            0x3604_0083,
            0x7DAA_0480,
            skip1,
            0xD765_0002,
            0x0001_00C1,
            0xBE84_047E,
            0xBE88_147E,
            0xBE86_047E,
            0xD766_0003,
            0x0002_04C1,
            0x7E04_0280,
            0x7D24_0608,
            first,
            0xBE84_1004,
            0x7E04_0204,
        ];
        w.extend([0xD800_0000, 0x0000_0201]);
        w.extend([0xBEFE_0406, 0xD765_0003, 0x0001_007E, 0x7E08_0502, 0xD766_0002, 0x0002_067F, 0x4A04_0404]);
        w.extend(DS_WRITE_V1_V2);
        w.push(S_ENDPGM);
        w
    };
    out.push(("allocation by the first lane left, 64", allocation(skip(23), skip(4)), row(64)));
    out.push(("allocation, no outer skip, 64", allocation(0xBF80_0000, skip(4)), row(64)));
    out.push(("allocation, no skips, 64", allocation(0xBF80_0000, 0xBF80_0000), row(64)));

    // a_skip_goes_around_a_loop_only_its_lanes_go_round_in
    let mut w = vec![V_LSHLREV_V1_2_V0, V_AND_V1_1_V0, 0x7E04_0300];
    w.extend(CMP_S0_V1_EQ_0);
    w.extend([AND_SAVEEXEC_S2_S0, skip(3)]);
    w.extend([0x2C04_0481, 0x7DAA_0480, 0xBF89_FFFD, RESTORE_EXEC_S2]);
    w.extend(DS_WRITE_V1_V2);
    w.push(S_ENDPGM);
    out.push(("per-lane loop under a skip (no wave ops), 64", w, row(64)));

    // a_skip_stays_where_running_its_code_with_no_lane_would_show, with a
    // count in the skipped code.
    let handed = |back: bool| {
        let mut w = vec![V_LSHLREV_V1_2_V0, 0xBE8A_0380, V_AND_V1_1_V0]; // s_mov_b32 s10, 0
        w.extend(CMP_S0_V1_EQ_0);
        w.extend([
            AND_SAVEEXEC_S2_S0,
            skip(10),
            0xBE8B_030A, // s_mov_b32 s11, s10
            0xBE8A_0385, // s_mov_b32 s10, 5
            0x3604_0082, // v_and_b32 v2, 2, v0
            0xD4C2_0000,
            0x0002_0480, // v_cmp_eq_u32 s[0:1], 0, v2
            BCNT_S0,
            V_MOV_V2_S0,
        ]);
        w.extend(DS_WRITE_V1_V2);
        w.push(if back { 0xBE8A_030B } else { 0xBF80_0000 }); // s_mov_b32 s10, s11 / s_nop
        w.extend([RESTORE_EXEC_S2, 0x7E04_020A]); // v_mov_b32 v2, s10
        w.extend(DS_WRITE_V1_V2);
        w.push(S_ENDPGM);
        w
    };
    // a_skip_goes_around_a_loop_only_its_lanes_go_round_in, with a count
    // after the loop, in the skipped code.
    let mut w = vec![V_LSHLREV_V1_2_V0, V_AND_V1_1_V0, 0x7E04_0300]; // v_mov_b32 v2, v0
    w.extend(CMP_S0_V1_EQ_0);
    w.extend([AND_SAVEEXEC_S2_S0, skip(12)]);
    w.extend([
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x2C04_0481, // v_lshrrev_b32 v2, 1, v2
        0x7DAA_0480, // v_cmpx_ne_u32 exec, 0, v2
        0xBF89_FFFD, // s_cbranch_execnz -> the shift
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0x3604_0082, // v_and_b32 v2, 2, v0
        0xD4C2_0000,
        0x0002_0480, // v_cmp_eq_u32 s[0:1], 0, v2
        BCNT_S0,
        V_MOV_V2_S0,
    ]);
    w.extend(DS_WRITE_V1_V2);
    w.push(RESTORE_EXEC_S2);
    w.extend(DS_WRITE_V1_V0);
    w.push(S_ENDPGM);
    out.push(("count after a per-lane loop in an if, 64", w.clone(), row(64)));
    out.push(("count after a per-lane loop in an if, 256", w, row(256)));

    // atomics_of_one_kind_accumulate_in_divergent_code (cf3bf027): some
    // lanes add to a dword twice, every lane reads the total after the join;
    // and a sum then an OR of one dword, whose order shows.
    let lds = |second: [u32; 2]| {
        let mut w = vec![V_LSHLREV_V1_2_V0, 0xBE80_047E, 0x7DA4_0080, skip(4)];
        w.extend([0xD800_0000, 0x0000_0001]); // ds_add_u32 v1, v0
        w.extend(second);
        w.push(RESTORE_EXEC);
        w.extend(DS_READ_V2_V1_4);
        w.extend(DS_WRITE_V1_V2);
        w.push(S_ENDPGM);
        w
    };
    out.push(("LDS adds in an if, read after it, 64", lds([0xD800_0000, 0x0000_0001]), row(64)));
    out.push(("LDS add then or in an if, read after it, 64", lds([0xD828_0000, 0x0000_0001]), row(64)));

    out.push(("count in an if that hands s10 back, 64", handed(true), row(64)));
    out.push(("count in an if that hands s10 back, 256", handed(true), row(256)));
    out.push(("count in an if that leaves s10 changed, 64", handed(false), row(64)));
    out.push(("count in an if that leaves s10 changed, 256", handed(false), row(256)));
    out
}

fn lower_native(words: &[u32], threads: [u32; 3]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15 | u32::from(threads[1] > 1) << 11 | 2 << 1,
            threads,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

// ---- the port's cases and the walk's (mango `halves_tests.rs`, `walk_tests.rs`) ----

const VCC: u32 = 106;
const EXEC: u32 = 126;
const LITERAL: u32 = 255;
const fn k(n: u32) -> u32 {
    128 + n
}
const fn v(n: u32) -> u32 {
    256 + n
}
const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | (vsrc1 & 0xFF) << 9 | src0
}
const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}
const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | (vsrc1 & 0xFF) << 9 | src0
}
const fn vop3c(op: u32, sdst: u32, src0: u32, src1: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | sdst, src0 | src1 << 9]
}
const fn sop1(op: u32, sdst: u32, src: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | src
}
const fn sop2(op: u32, sdst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | src1 << 8 | src0
}
const fn sopp(op: u32, words: i32) -> u32 {
    0xBF80_0000 | op << 16 | (words as u32 & 0xFFFF)
}

const V_MOV: u32 = 0x01;
const V_READFIRSTLANE: u32 = 0x02;
const V_LSHLREV: u32 = 0x1A;
const V_AND: u32 = 0x1B;
const V_XOR: u32 = 0x1D;
const V_ADD: u32 = 0x25;
const V_SUBREV: u32 = 0x27;
const V_CMP_LT_U32: u32 = 0xC1;
const V_CMP_EQ_U32: u32 = 0xC2;
const V_CMP_GT_U32: u32 = 0xC4;
const V_CMP_NE_U32: u32 = 0xC5;
const V_CMPX_GT_U32: u32 = 0xD4;
const S_MOV_B32: u32 = 0x03;
const S_MOV_B64: u32 = 0x04;
const S_BCNT1_B64: u32 = 0x10;
const S_AND_SAVEEXEC_B64: u32 = 0x24;
const S_ADD_I32: u32 = 0x02;
const S_AND_B64: u32 = 0x0F;
const V_MBCNT_LO_V9: [u32; 2] = [0xD765_0009, 0x0001_00C1];
const EXECZ: u32 = 0x08;
const EXECNZ: u32 = 0x09;
const V_OR: u32 = 0x1C;
const V_MUL_U24: u32 = 0x0B;

const fn store(data: u32, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x8002_0001 | data << 8]
}
const fn ds_write(addr: u32, data: u32) -> [u32; 2] {
    [0xD834_0000, addr | data << 8]
}
const fn ds_read(dst: u32, addr: u32) -> [u32; 2] {
    [0xD8D8_0000, addr | dst << 24]
}

const PROLOGUE: [u32; 4] = [
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
    0xFA00_0000,
    vop2(V_LSHLREV, 1, k(2), v(0)),
];

const WALK_WAVE_SUM_V16_S12: [u32; 19] = [
    0xBE80_25C1,
    0xD501_0002,
    0x0002_2080,
    0x4A04_04E9,
    0xDE54_C102,
    0x4A04_04E9,
    0x9360_1202,
    0x4A04_04E9,
    0x0009_2402,
    0x4A04_04FA,
    0xFF09_4002,
    0xD778_0003,
    0x0201_0102,
    0x4A04_0503,
    0xD760_0002,
    0x0001_4102,
    0x4A04_0402,
    0xD760_000C,
    0x0001_0102,
];

fn branch(lanes: &[u32], body: &[u32]) -> Vec<u32> {
    branch_saving(20, lanes, body)
}

fn branch_saving(save: u32, lanes: &[u32], body: &[u32]) -> Vec<u32> {
    let mut w = lanes.to_vec();
    w.push(sop1(S_AND_SAVEEXEC_B64, save, VCC));
    w.push(sopp(EXECZ, body.len() as i32));
    w.extend(body);
    w.push(sop1(S_MOV_B64, EXEC, save));
    w
}

fn count_in_branch() -> Vec<u32> {
    let mut body = vop3c(V_CMP_GT_U32, 14, k(40), v(0)).to_vec();
    body.push(sop1(S_BCNT1_B64, 16, 14));
    body.push(vop1(V_MOV, 2, 16));
    body.extend(store(2, 0));
    let mut w = PROLOGUE.to_vec();
    w.push(vop2(V_AND, 2, k(1), v(0)));
    w.push(vopc(V_CMP_EQ_U32, k(0), v(2)));
    w.extend(branch(&[], &body));
    w.push(S_ENDPGM);
    w
}

fn first_lane_in_branch() -> Vec<u32> {
    let body = [
        vop2(V_LSHLREV, 3, k(1), v(0)),
        vop1(V_READFIRSTLANE, 16, v(3)),
        vop1(V_MOV, 2, 16),
        store(2, 0)[0],
        store(2, 0)[1],
    ];
    let mut w = PROLOGUE.to_vec();
    w.extend(V_MBCNT_LO_V9);
    w.push(vopc(V_CMP_LT_U32, k(19), v(0)));
    w.extend(branch(&[], &body));
    w.push(S_ENDPGM);
    w
}

fn loop_by_lane() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        vop2(V_AND, 3, k(3), v(0)),
        vop2(V_ADD, 3, k(1), v(3)),
        vop1(V_MOV, 4, k(0)),
        sop1(S_MOV_B32, 17, k(0)),
        sop1(S_MOV_B64, 12, EXEC),
        sop1(S_BCNT1_B64, 16, EXEC),
        vop2(V_ADD, 4, 16, v(4)),
        sop2(S_ADD_I32, 17, 17, k(1)),
        vop2(V_SUBREV, 3, k(1), v(3)),
        vopc(V_CMP_NE_U32, k(0), v(3)),
        sop2(S_AND_B64, EXEC, EXEC, VCC),
        sopp(EXECNZ, -7),
        sop1(S_MOV_B64, EXEC, 12),
        vop1(V_MOV, 5, 17),
    ]);
    w.extend(store(4, 0));
    w.extend(store(5, 256));
    w.push(S_ENDPGM);
    w
}

fn branch_in_loop_by_lane() -> Vec<u32> {
    let mut count = vop3c(V_CMP_GT_U32, 14, k(64), v(0)).to_vec();
    count.push(sop1(S_BCNT1_B64, 16, 14));
    count.push(vop2(V_ADD, 4, 16, v(4)));
    let mut body = branch(&[vopc(V_CMP_EQ_U32, k(0), v(5))], &count);
    body.extend([
        vop2(V_SUBREV, 3, k(1), v(3)),
        vopc(V_CMP_NE_U32, k(0), v(3)),
        sop2(S_AND_B64, EXEC, EXEC, VCC),
    ]);
    let back = -(body.len() as i32 + 1);
    let mut w = PROLOGUE.to_vec();
    w.extend([
        vop2(V_AND, 3, k(3), v(0)),
        vop2(V_ADD, 3, k(1), v(3)),
        vop1(V_MOV, 4, k(0)),
        vop2(V_AND, 5, k(1), v(0)),
        sop1(S_MOV_B64, 12, EXEC),
    ]);
    w.extend(body);
    w.push(sopp(EXECNZ, back));
    w.push(sop1(S_MOV_B64, EXEC, 12));
    w.extend(store(4, 0));
    w.push(S_ENDPGM);
    w
}

fn lds_in_branch() -> Vec<u32> {
    let mut body = ds_write(1, 0).to_vec();
    body.extend([sop1(S_MOV_B32, 18, LITERAL), 128]);
    body.push(vop2(V_XOR, 6, 18, v(1)));
    body.extend(ds_read(7, 6));
    body.extend(store(7, 0));
    let mut w = PROLOGUE.to_vec();
    w.push(vop2(V_AND, 2, k(1), v(0)));
    w.push(vopc(V_CMP_EQ_U32, k(0), v(2)));
    w.extend(branch(&[], &body));
    w.push(S_ENDPGM);
    w
}

fn sum_in_branch() -> Vec<u32> {
    let mut body = vec![vop1(V_MOV, 16, v(0))];
    body.extend(WALK_WAVE_SUM_V16_S12);
    body.push(sop1(S_MOV_B64, EXEC, 0));
    body.push(vop1(V_MOV, 2, 12));
    body.extend(store(2, 0));
    let mut w = PROLOGUE.to_vec();
    w.push(vopc(V_CMP_GT_U32, k(50), v(0)));
    w.extend(branch(&[], &body));
    w.push(S_ENDPGM);
    w
}

fn count_after_return() -> Vec<u32> {
    let rest = count_in_branch();
    let mut w = PROLOGUE.to_vec();
    w.push(vopc(V_CMPX_GT_U32, k(56), v(0)));
    let tail = &rest[PROLOGUE.len()..];
    w.push(sopp(EXECZ, tail.len() as i32 - 1));
    w.extend(tail);
    w
}

fn flag_in_branch(active: u32, skip: u32) -> Vec<u32> {
    let mut rest = ds_read(3, 9).to_vec();
    rest.push(vop1(V_MOV, 6, k(1)));
    rest.extend(ds_write(9, 6));
    let mut body = vec![vop1(V_MOV, 2, k(1))];
    body.extend(ds_write(9, 2));
    body.push(0xBF07_8001);
    body.push(sopp(0x05, rest.len() as i32));
    body.extend(rest);
    let mut w = PROLOGUE.to_vec();
    w.extend([sop1(S_MOV_B32, 0, LITERAL), active, sop1(S_MOV_B32, 1, k(skip)), vop1(V_MOV, 9, k(0))]);
    w.extend(ds_write(9, 9));
    w.extend(branch(&[vopc(V_CMP_GT_U32, 0, v(0))], &body));
    w.extend(ds_read(5, 9));
    w.push(vop2(V_ADD, 5, k(1), v(5)));
    w.extend(store(5, 0));
    w.push(S_ENDPGM);
    w
}

fn lanes_between(lo: u32, hi: u32) -> Vec<u32> {
    let mut w = vec![vopc(V_CMP_LT_U32, k(lo - 1), v(4))];
    if hi < 64 {
        w.extend(vop3c(V_CMP_GT_U32, 14, k(hi), v(4)));
        w.push(sop2(S_AND_B64, VCC, VCC, 14));
    }
    w
}

fn read_first_and_store() -> Vec<u32> {
    let mut w = vec![
        vop2(V_LSHLREV, 3, k(1), v(0)),
        vop1(V_READFIRSTLANE, 16, v(3)),
        vop1(V_MOV, 2, 16),
    ];
    w.extend(store(2, 0));
    w
}

fn first_lane_upper(lo: u32, hi: u32, nested: bool) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend(V_MBCNT_LO_V9);
    w.push(vop2(V_AND, 4, k(63), v(0)));
    let inner = |body: &[u32]| branch_saving(22, &lanes_between(lo, hi), body);
    if nested {
        let body = inner(&read_first_and_store());
        w.extend(branch(&lanes_between(16, 64), &body));
    } else {
        w.extend(inner(&read_first_and_store()));
    }
    w.push(S_ENDPGM);
    w
}

fn thread_ids(shape: [u32; 3]) -> Vec<u32> {
    let mut w = PROLOGUE[..3].to_vec();
    w.extend(V_MBCNT_LO_V9);
    if shape[1] == 1 {
        w.push(vop2(V_ADD, 7, k(1), v(0)));
        w.push(vop2(V_LSHLREV, 1, k(2), v(0)));
    } else {
        w.push(vop2(V_LSHLREV, 7, k(8), v(1)));
        w.push(vop2(V_OR, 7, v(7), 0));
        w.push(vop2(V_ADD, 7, k(1), v(7)));
        w.push(vop2(V_MUL_U24, 4, k(shape[0]), v(1)));
        w.push(vop2(V_ADD, 4, v(0), 4));
        w.push(vop2(V_LSHLREV, 1, k(2), v(4)));
    }
    w.extend(store(7, 0));
    w.push(S_ENDPGM);
    w
}

fn far_early_out() -> Vec<u32> {
    let gate = [
        0x7D84_0001, 0xBE90_106A, 0xBF06_8010, 0x8511_8281, 0x7E02_0211, 0x3404_0082, 0xE070_1000,
        0x8002_0102,
    ];
    let jump = [0xBE8E_1F00, 0x800E_FF0E, 4 * (4 + gate.len() as u32), 0x820F_800F, 0xBE80_200E];
    let mut w = vec![0x7D88_0000, 0xBE8C_246A, 0xBF89_0000 | jump.len() as u32];
    w.extend_from_slice(&jump);
    w.extend_from_slice(&gate);
    w
}

fn wave_prefix(by_lane: bool) -> Vec<u32> {
    let address = if by_lane { 0x3410_0082 } else { 0x7E10_0210 };
    vec![
        0x2C0E_0086, 0x3410_0E82, 0x4A12_0E8A, 0xD760_0013, 0x0201_7F09, 0x7E12_0213, 0xD834_0000,
        0x0000_0908, 0xBF8C_C07F, 0xBF8A_0000, 0x7E10_0280, 0xBE80_047E, 0x7DAA_0E80, 0xBF88_0011,
        0xBE86_047E, 0xBE92_0380, 0xBE91_0380, 0xBF82_0002, 0x87FE_0614, 0x7E22_0508, 0x8F10_8212,
        0x8112_8112, address, 0xD8D8_0000, 0x0800_0008, 0xBF8C_C07F, 0x4A10_1011, 0xBE94_047E,
        0x7DA4_0E12, 0x8A86_7E06, 0xBF85_FFF3, 0xBEFE_0400, 0x3402_0082, 0xE070_1000, 0x8002_0801,
    ]
}

/// (name, words, lds bytes, threads)
type WCase = (&'static str, Vec<u32>, u32, [u32; 3]);

fn walk_cases() -> Vec<WCase> {
    let one = [64, 1, 1];
    let branch = |body: Vec<u32>| {
        let mut w = PROLOGUE[..3].to_vec();
        w.extend(body);
        w.push(S_ENDPGM);
        w
    };
    vec![
        ("branch: a far early-out then a count, 128", branch(far_early_out()), 0, [128, 1, 1]),
        ("branch: a prefix of wave totals, 256", branch(wave_prefix(false)), 512, [256, 1, 1]),
        ("branch: a prefix read by lane, 256", branch(wave_prefix(true)), 512, [256, 1, 1]),
        ("walk: a count in a branch", count_in_branch(), 0, one),
        ("walk: a first lane in a branch", first_lane_in_branch(), 0, one),
        ("walk: a loop by lane", loop_by_lane(), 0, one),
        ("walk: LDS in a branch", lds_in_branch(), 512, one),
        ("walk: a sum in a branch", sum_in_branch(), 0, one),
        ("walk: a count after a return", count_after_return(), 0, one),
        ("walk: a branch in a loop by lane", branch_in_loop_by_lane(), 0, one),
        ("walk: an LDS flag in a branch", flag_in_branch(40, 0), 512, one),
        ("walk: an LDS flag past a skip", flag_in_branch(40, 1), 512, one),
        ("walk: an LDS flag one lane raises", flag_in_branch(1, 0), 512, one),
        ("walk: an LDS flag no lane raises", flag_in_branch(0, 0), 512, one),
        ("upper: a first lane, upper half only, 64", first_lane_upper(32, 64, false), 0, one),
        ("upper: a first lane, upper half only, 128", first_lane_upper(32, 64, false), 0, [128, 1, 1]),
        ("upper: a first lane, lanes 40..48, 64", first_lane_upper(40, 48, false), 0, one),
        ("upper: a first lane, lanes 40..48, 128", first_lane_upper(40, 48, false), 0, [128, 1, 1]),
        ("upper: a first lane, upper half only, nested, 64", first_lane_upper(32, 64, true), 0, one),
        ("upper: a first lane, upper half only, nested, 128", first_lane_upper(32, 64, true), 0, [128, 1, 1]),
        ("upper: a first lane, lanes 40..48, nested, 64", first_lane_upper(40, 48, true), 0, one),
        ("upper: a first lane, lanes 40..48, nested, 128", first_lane_upper(40, 48, true), 0, [128, 1, 1]),
        ("upper: thread ids, 64", thread_ids(one), 0, one),
        ("upper: thread ids, 128", thread_ids([128, 1, 1]), 0, [128, 1, 1]),
        ("upper: thread ids, 8 x 8", thread_ids([8, 8, 1]), 0, [8, 8, 1]),
        ("upper: thread ids, 16 x 8", thread_ids([16, 8, 1]), 0, [16, 8, 1]),
    ]
}

fn walk_native(words: &[u32], lds_bytes: u32, threads: [u32; 3]) -> NativeProgram {
    let id_vgprs = if threads[1] > 1 { 2 } else { 1 };
    let param = |root, user_data, sgprs, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![param(RootType::Constants, 0, 4, 0), param(RootType::Table, 4, 1, 1)],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (lds_bytes / 512) << 15 | (id_vgprs - 1) << 11 | 5 << 1,
            threads,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `native` translated with `options`, or why not.
fn made(native: &NativeProgram, options: Options) -> Result<Vec<u8>, String> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| format!("ir: {e}"))?;
    let st = structure::structure(&p).map_err(|e| format!("structure: {e}"))?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))
        .map_err(|e| format!("track: {e}"))?;
    let io = io::raise(&p, native).map_err(|e| format!("io: {e}"))?;
    let bytes = dxbc::build(&[]);
    let c = dxbc::Container::parse(&bytes).expect("container");
    super::emit_with(&c, native, &p, &st, &io, &res, options)
        .map(|s| s.dxil)
        .map_err(|e| e.to_string())
}

/// The launcher's halves (`tools/macos/play-main-mac.sh`) with no half
/// answering alone: a program that translates so is exact across its halves.
fn exact() -> Options {
    Options {
        host_wave32: true,
        narrow_waves: true,
        halves_exchange: true,
        halves_walk: true,
        halves_whole_wave: true,
        lds_rounds: true,
        ..Options::default()
    }
}

/// The launcher's halves: with half-local reads and unsynced LDS for what
/// is not made exact.
fn launcher() -> Options {
    Options {
        halves_local: true,
        halves_shared_lds: true,
        ..exact()
    }
}

/// The cases 64bitMango keeps at `WaveSize(64)` (the module notes).
const WIDE_THERE: [&str; 7] = [
    "quad permute, 96",
    "count under a wave's own branch, 256",
    "wave sum in a loop a wave counts for itself, 128",
    "counts in a loop from a wave's own start, 1024",
    "wave sum and a store under a wave's own skip, 256",
    "count in an if that leaves s10 changed, 256",
    "branch: a prefix read by lane, 256",
];

/// The cases this line does not make exact.
const NOT_EXACT_HERE: [&str; 8] = [
    "count under a wave's own branch, 256",
    "wave sum in a loop a wave counts for itself, 128",
    "counts in a loop from a wave's own start, 1024",
    "wave sum under a wave's own skip, 256",
    "wave sum and a store under a wave's own skip, 256",
    "count in an if that hands s10 back, 256",
    "count in an if that leaves s10 changed, 256",
    "branch: a prefix read by lane, 256",
];

/// In halves there, not exact here.
const ONLY_THERE: [&str; 2] = [
    "wave sum under a wave's own skip, 256",
    "count in an if that hands s10 back, 256",
];

fn cases() -> Vec<(&'static str, NativeProgram)> {
    let lower = lower_cases()
        .into_iter()
        .map(|(name, words, threads)| (name, lower_native(&words, threads)));
    let walk = walk_cases()
        .into_iter()
        .map(|(name, words, lds, threads)| (name, walk_native(&words, lds, threads)));
    lower.chain(walk).collect()
}

/// The tables name cases there are, each once, and say what the module
/// notes say of them.
#[test]
fn the_tables_name_the_cases() {
    let names: Vec<&str> = cases().iter().map(|c| c.0).collect();
    for (n, name) in names.iter().enumerate() {
        assert!(!names[..n].contains(name), "{name} twice");
    }
    for name in WIDE_THERE.iter().chain(&NOT_EXACT_HERE) {
        assert!(names.contains(name), "{name}: no such case");
    }
    let only_there: Vec<&str> = NOT_EXACT_HERE
        .iter()
        .copied()
        .filter(|n| !WIDE_THERE.contains(n))
        .collect();
    assert_eq!(only_there, ONLY_THERE);
    let only_here: Vec<&str> = WIDE_THERE
        .iter()
        .copied()
        .filter(|n| !NOT_EXACT_HERE.contains(n))
        .collect();
    assert_eq!(only_here, ["quad permute, 96"]);
}

/// Every case but [`NOT_EXACT_HERE`]'s translates with no half answering
/// alone, and the launcher's half-local reads then change nothing in it;
/// those cases are refused so, and translate with half-local reads.
#[test]
fn the_cases_are_exact_here_but_the_ones_named() {
    for (name, native) in cases() {
        let strict = made(&native, exact());
        let local = made(&native, launcher());
        if NOT_EXACT_HERE.contains(&name) {
            let why = strict.err().unwrap_or_else(|| panic!("{name}: made exact"));
            assert!(why.contains("wave64 on a 32-lane host"), "{name}: {why}");
            assert!(local.is_ok(), "{name}: {local:?}");
        } else {
            let dxil = strict.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(local.as_ref() == Ok(&dxil), "{name}: the launcher's form is another");
        }
    }
}

/// Prints what this line makes of each case, for the tables above:
/// `cargo test -p gdkrt-shader --lib mango_halves -- --ignored --nocapture`.
#[test]
#[ignore]
fn list_the_cases() {
    for (name, native) in cases() {
        let show = |options| match made(&native, options) {
            Ok(_) => "translated".to_owned(),
            Err(e) => e,
        };
        let ordered = Options {
            lds_order: true,
            ..exact()
        };
        println!(
            "{name} | exact: {} | with HALVES_LDS_ORDER: {} | launcher: {}",
            show(exact()),
            show(ordered),
            show(launcher())
        );
    }
}

/// Without this line's hand-overs the cases that read across the halves
/// are refused, as before them: what the test above shows is their work.
#[test]
fn most_cases_need_the_hand_overs() {
    let plain = Options {
        host_wave32: true,
        narrow_waves: true,
        ..Options::default()
    };
    let refused = cases()
        .iter()
        .filter(|(_, native)| made(native, plain).is_err())
        .count();
    assert!(refused > cases().len() / 2, "{refused} of {}", cases().len());
}
