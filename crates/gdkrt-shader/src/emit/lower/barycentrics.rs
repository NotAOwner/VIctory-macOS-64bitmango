//! Barycentric input VGPRs loaded where a value is first made of them
//! ([`lower_on_use`], from 64bitMango 034baa34).
//!
//! A pixel program's I and J registers are read as values through
//! `SV_Barycentrics` ([`Lower::barycentric_input`]). DXIL has one such
//! input for perspective weights and one for affine ones, each with one
//! sampling location (center, centroid or sample). [`Lower::inputs`] loads
//! every barycentric register the program reads on entry, also those it
//! only hands to `v_interp_*` (which the host interpolates by itself), so
//! the first kind of a class in register order takes the class's input: a
//! program that interpolates at one location and computes with the weights
//! of another (interpolation at the samples, arithmetic on the center
//! weights) was refused with [`BARYCENTRICS_READ`], though it needs one
//! input only.
//!
//! Such a program is made again with the registers left unloaded on entry
//! (`emit`, `emit_form_with`): one is loaded when an instruction first
//! reads it as a value ([`Lower::get`]) or a join takes it over an edge a
//! lane can come along ([`Lower::fill_phis`]), so only the kinds read as
//! values ask for an input. Two locations of one class read as values stay
//! refused, as do pull-model weights.
//!
//! Only programs the first form refuses are made this way: every other
//! translation is what it was (that port makes all its programs without
//! the input first, and so declares none for interpolation alone; here
//! every interpolating pixel program declares one, as before).

use super::*;

impl Lower<'_> {
    /// The value of `v`, loaded now, if it is a barycentric input VGPR
    /// left unloaded on entry (the module notes); `None` if it is not one.
    pub(super) fn barycentric_on_use(&mut self, v: Value) -> Option<Val> {
        if !self.barycentrics_on_use {
            return None;
        }
        let (kind, index) = self.x.io.inputs.iter().find_map(|&(w, i)| match i {
            Input::Barycentric { kind, index } if w == v => Some((kind, index)),
            _ => None,
        })?;
        let val = self.barycentric_input(kind, index);
        self.vals.insert(v, val);
        Some(val)
    }

    /// What the join `phi` of block `b` takes for `arg`, a value with no
    /// form yet, over its edge `n` from block `q`, where a lane reads the
    /// join: a barycentric input VGPR left unloaded on entry is loaded if a
    /// lane can come along the edge with it. One that every lane
    /// overwrites first ([`Lower::overwritten_movreld_edge`]) stays
    /// missing, for which [`Lower::fill_phis`] takes any value, and an edge
    /// no lane takes needs none.
    pub(super) fn barycentric_joined(
        &mut self,
        arg: Value,
        b: usize,
        phi: &Phi,
        n: usize,
        q: usize,
    ) -> Option<Val> {
        if !self.barycentrics_on_use
            || !self.x.io.inputs.iter().any(|&(w, i)| w == arg && matches!(i, Input::Barycentric { .. }))
            || self.never_taken(q, b)
            || self.dead_on_edge(b, n, phi.reg)
        {
            return None;
        }
        if self.overwritten_movreld_edge(b, phi, n).is_some() {
            return Some(Val::Missing(BARYCENTRICS_READ));
        }
        self.barycentric_on_use(arg)
    }
}
