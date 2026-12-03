//! Loop limits kept at an exit branch the loop already has
//! ([`Mac::limit_exits`], `emit::Options::limit_exits`,
//! `LIMIT_EXITS=1`). From 64bitMango e969acb2 (`emit/limit_exits.rs`,
//! `emit/lower/forced_exits.rs`), after SlaktarnVI / avatarmanz e823263
//! (`find_forced_exits`).
//!
//! A loop the console jumps back to without a test (its latch ends in
//! `s_branch` to the header, as its compiler lays out a rotated loop) is cut
//! at its iteration limit ([`LOOP_LIMIT`]) by a return from inside the loop:
//! the lane leaves the program there. The host compiler then keeps every
//! value the code after the loop might read live around the whole loop, on
//! every path. With the switch the limit is kept at an exit branch the loop
//! already has and every iteration passes (the latest branch on the
//! dominator path from the latch up to the header that leaves the loop one
//! way and stays in it the other): the back edge only counts, and a lane
//! past the limit leaves the loop at that branch, at most one iteration
//! later, and runs the code after it. avatarmanz measured one compute
//! program at 374 host registers with the return (spilling) and 144 through
//! its exit (none).
//!
//! What differs from the translation without it: only a lane that reaches
//! the limit. Without the switch it leaves the program (a pixel is
//! discarded); with it it leaves the loop after at most one iteration more
//! and goes on with the code after the loop, with the values the loop had
//! by then. A loop that ends by itself below the limit computes the same.
//!
//! Not for a program lowered in group lockstep (`emit::lockstep`), whose
//! branches whole groups take and whose loops hold group barriers.

use super::*;

thread_local! {
    /// Loops whose limit a translation kept at an exit, in the translations
    /// this thread made with [`Mac::limit_exits`] since [`take_limit_exits`]
    /// (a program lowered more than once counts each time: only none or
    /// some is meant).
    static KEPT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// [`KEPT`], and 0 from here on.
pub(crate) fn take_limit_exits() -> u32 {
    KEPT.replace(0)
}

impl Lower<'_> {
    /// The loops jumped back to without a test (their single latch ends in
    /// a jump to the header) whose limit can be kept at an exit branch
    /// instead of a return: the latest branch on the dominator path from the
    /// latch up to the header that leaves the loop one way and stays in it
    /// the other. Every iteration passes it, so a lane past the limit leaves
    /// there, at most one iteration later, through an exit the loop has.
    /// Nothing without [`Mac::limit_exits`].
    pub(super) fn find_forced_exits(&mut self, order: &[usize]) {
        if !self.x.mac.limit_exits || self.counters.is_empty() || self.lockstep.is_some() {
            return;
        }
        let p = self.x.p;
        let st = self.x.st;
        let idom = crate::ir::idoms(&p.blocks, order, &self.rpo);
        let reached = |s: &Self, q: usize| s.block[q].is_some() && s.rpo[q] != usize::MAX;
        let back = |s: &Self, from: usize, to: usize| {
            s.counters.contains_key(&to) && s.rpo[to] <= s.rpo[from]
        };
        let mut headers: Vec<usize> = self.counters.keys().copied().collect();
        headers.sort_by_key(|&h| self.rpo[h]);
        let mut taken_blocks = HashSet::new();
        for h in headers {
            let latches: Vec<usize> = p.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|&q| reached(self, q) && self.rpo[h] <= self.rpo[q])
                .collect();
            let [latch] = latches[..] else { continue };
            if !matches!(st.exits[latch], LaneExit::Jump(t) if t == h) {
                continue;
            }
            // The natural loop of the back edge.
            let mut body = HashSet::from([h]);
            let mut stack = vec![latch];
            while let Some(x) = stack.pop() {
                if reached(self, x) && body.insert(x) {
                    stack.extend(p.blocks[x].preds.iter().copied());
                }
            }
            let mut d = latch;
            loop {
                if let LaneExit::Branch {
                    taken, not_taken, ..
                } = st.exits[d]
                    && body.contains(&taken) != body.contains(&not_taken)
                    && !back(self, d, taken)
                    && !back(self, d, not_taken)
                    && !taken_blocks.contains(&d)
                {
                    let out = if body.contains(&taken) { not_taken } else { taken };
                    taken_blocks.insert(d);
                    self.forced_exits.insert(d, (h, out));
                    self.counted_only.insert(h);
                    KEPT.set(KEPT.get() + 1);
                    break;
                }
                if d == h || idom[d] == usize::MAX || idom[d] == d {
                    break;
                }
                d = idom[d];
            }
        }
    }

    /// At the exit branch that keeps loop `header`'s limit (`out` the
    /// successor that leaves the loop): `cond` (the branch goes to `taken`
    /// when it holds), also taken past the limit if `out` is `taken`, or
    /// also not taken past it otherwise.
    pub(super) fn forced_exit_cond(&mut self, cond: V, header: usize, out: usize, taken: usize) -> V {
        let (count, _) = self.counters[&header];
        let limit = self.s.m.i32(super::super::loop_limit());
        if out == taken {
            let past = self.s.m.cmp(self.cur, pred::IUGE, count, limit);
            self.s.m.bin(self.cur, Bin::Or, cond, past)
        } else {
            let within = self.s.m.cmp(self.cur, pred::IULT, count, limit);
            self.s.m.bin(self.cur, Bin::And, cond, within)
        }
    }

    /// A jump back to `header` whose limit is kept at an exit: the count
    /// goes up, and the jump is taken whatever it is.
    pub(super) fn count_up(&mut self, header: usize) {
        let c = self.cur;
        let (phi, _) = self.counters[&header];
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(c, Bin::Add, phi, one);
        self.counters
            .get_mut(&header)
            .expect("header")
            .1
            .push((next, c));
    }
}
