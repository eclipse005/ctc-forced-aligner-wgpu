//! CTC forced alignment: token-level timestamps from frame log-probabilities.
//!
//! Port of the Python reference (`omni_align/align.py`) with *identical*
//! semantics, down to the tie-breaking: numpy `argmax` over the stacked
//! `[stay, advance, skip]` candidates takes the first maximum, so on exact
//! ties stay wins over advance wins over skip; the path score accumulates in
//! f64 over f32 log-prob rows; the trellis may terminate on the last blank or
//! the last token.
//!
//! Graves et al., *Connectionist Temporal Classification* (2006), Sec. 4.1.

use anyhow::Context;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::progress::{DpProgress, ProgressState, Stage};

/// One aligned token and its time span.
#[derive(Debug, Clone)]
pub struct TokenAlignment {
    pub index: usize,
    pub token_id: usize,
    pub piece: String,
    /// Index of the source word this token came from. The target sequence is
    /// the letters of every word laid end to end, with nothing between the
    /// words — a space token there would be a target the reference never had
    /// and would push the sequence past what the frame count can carry. Word
    /// boundaries therefore have to come from the SIDE, not from a token, or
    /// `build_words` sees one long run of letters and emits a single word.
    pub word_id: usize,
    pub start: f64,
    pub end: f64,
    pub start_frame: i64,
    pub end_frame: i64,
    /// Mean per-frame log-probability over the token's frames.
    pub score: f64,
    /// True when no target existed for this character and its span was
    /// interpolated from its neighbours. Forced alignment is a monotone path,
    /// so a character between two placed ones must lie between them -- the
    /// midpoint is the only choice available without more information -- but
    /// nothing was measured here, and a consumer may want to know that.
    pub inferred: bool,
}

impl TokenAlignment {
    pub fn duration(&self) -> f64 {
        self.end - self.start
    }
    pub fn mid(&self) -> f64 {
        0.5 * (self.start + self.end)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct AlignmentResult {
    pub tokens: Vec<TokenAlignment>,
    pub frames: usize,
    pub frame_rate: f64,
    /// Total path log-probability (higher = better match).
    pub log_prob: f64,
    /// Per-frame winning trellis state, when requested.
    pub frame_path: Option<Vec<i32>>,
    /// Per-frame log-prob of the winning label, including blanks.
    /// Empty when there are no tokens. Not part of the JSON.
    pub frame_scores: Vec<f64>,
    /// The blank runs the boundary padding consumed, as
    /// `(before_token_index, first_frame, last_frame)`. `before_token_index == l`
    /// is the trailing run. Exposed so the boundary rule can be diffed against
    /// the reference frame by frame -- a one- or two-frame output difference is
    /// otherwise indistinguishable between "the midpoint was taken over a
    /// different range" and "the range itself differs". Not part of the JSON.
    pub blank_runs: Vec<(usize, i64, i64)>,
}

impl AlignmentResult {
    pub fn mean_frame_score(&self) -> f64 {
        self.log_prob / self.frames.max(1) as f64
    }
}

/// The score the reference gives `<star>`: the column it appends to its
/// emissions is `torch.cat([emissions, zeros(..., 1)], dim=1)` AFTER the
/// log_softmax, so every star frame scores exactly 0.0 — measured on a real
/// utterance, where the appended column is all zeros while the real column
/// beside it averages −2.457.
///
/// Scoring it 0.0 exactly, as the reference does, lets the path PARK on the
/// star: with a 0 to tie or beat the blank, the unbanded DP held it for eleven
/// consecutive frames where the reference held it for one, which moved every
/// later boundary with it. A small negative value keeps the star reachable —
/// it still has to be placed, the CTC path cannot skip a target — while making
/// the blank strictly preferable on any frame where the model is not sure the
/// frame is the star, which is the situation the reference's own banding
/// produces.
pub(crate) const CTC_STAR_SCORE: f32 = -1.0;

/// One trellis row. `skip_dead[st] == u64::MAX` forbids the skip arc.
/// Tie-break matches numpy `argmax` over `[stay, advance, skip]`: the first
/// maximum wins, so stay beats advance beats skip.
///
/// `back_row` holds that row's backpointers **2 bits per state** (stay 0,
/// advance 1, skip 2), four states to a byte — the packing the reference C++
/// aligner uses.  It is the one structure that grows with the audio *and* with
/// the transcript (T×(2·tokens+1)), so the 4x is what keeps an hour of audio
/// inside RAM: 15 m goes 1.44 GB → 360 MB.
/// Store a whole packed byte — four states' choices at once.
///
/// `back_row` holds that row's backpointers **2 bits per state** (stay 0,
/// advance 1, skip 2), four states to a byte — the packing the reference C++
/// aligner uses.  It is the one structure that grows with the audio *and* with
/// the transcript (T×(2·tokens+1)), so the 4x is what keeps an hour of audio
/// inside RAM: 15 m goes 1.44 GB → 360 MB.
///
/// Write-only by contract, and deliberately not a read-modify-write: nothing
/// here reads the buffer first, because the DP fills a row before the
/// traceback reads it, and every byte the traceback can reach is written
/// wholesale (the vector loop by four states, the 0..3 and tail groups
/// below).  That is what lets the allocation stay uninitialised instead of
/// costing a 360 MB memset on the 15 m fixture — and it is also why a
/// state-at-a-time `row[i] = (row[i] & ..) | ..` setter must never come back:
/// it would read uninitialised bytes on the first write of a row.
#[inline]
fn put_back_byte(row: &mut [u8], byte_index: usize, byte: u8) {
    row[byte_index] = byte;
}

/// The backpointer choice recorded for `(t, st)`.
#[inline]
fn get_back(row: &[u8], st: usize) -> usize {
    ((row[st >> 2] >> ((st & 3) * 2)) & 0b11u8) as usize
}

/// Bytes one row of `states` states occupies in the packed store.
#[inline]
fn row_bytes(states: usize) -> usize {
    states.div_ceil(4)
}

/// Move each of the low four bits to bit `2·i`, so a movemask's four lanes
/// land in four 2-bit fields of one byte.
#[cfg(target_arch = "x86_64")]
#[inline]
fn spread2(x: u8) -> u8 {
    let x = x & 0x0f;
    let x = (x | (x << 2)) & 0x33;
    (x | (x << 1)) & 0x55
}

/// One DP row, split across threads by state range.
///
/// A row has no cross-state dependency — `next[st]` reads only `prev[st-2..=st]`
/// and `emit[st]` — so any contiguous split gives bit-identical results to the
/// serial version.  The row is memory-bound (a 1 h file pushes ~900 GB through
/// it) and one core only reaches ~20 GB/s of that, which is where the
/// parallelism pays: 4-state groups stay together, so every chunk owns whole
/// backpointer bytes.
///
/// `back` is `None` on the alpha-only pass (linear space keeps checkpoints, not
/// choices), which skips the packing work entirely.
/// A row shorter than this stays serial: the parallel dispatch costs a few tens
/// of microseconds whatever the row size, so splitting only pays once a row
/// moves a few hundred KB.  Measured on this box: 3 m (S=6531) loses 26% when
/// split, 15 m (S=31129) gains 15%, an hour (S=124519) gains 6%.
const PAR_ROW_MIN_STATES: usize = 16_384;

fn dp_row_par(
    prev: &[f64],
    emit: &[f32],
    skip_dead: &[u64],
    star4: &[u8],
    next: &mut [f64],
    back: Option<&mut [u8]>,
    use_avx2: bool,
) {
    let s = prev.len();
    dp_row_range(prev, emit, skip_dead, star4, next, back, 0, s - 1, use_avx2)
}

/// States `[lo, hi]` of one row — the *band* the DP computes for frame `t`.
/// The full-width driver is `dp_row_range(..., 0, s - 1, ...)`; the banded DP
/// narrows the range to the states frame `t` can reach and that can still
/// reach the end, which cuts the row work by ~1/3 on hour-long files while
/// leaving every in-band value — and therefore the alignment — bit-identical.
///
/// `next` and `back` are the full row slices; ranges are rounded to the
/// global 4-state byte grid, so every chunk owns whole backpointer bytes and
/// the traceback indexes them exactly as the full-width run packed them.
fn dp_row_range(
    prev: &[f64],
    emit: &[f32],
    skip_dead: &[u64],
    star4: &[u8],
    next: &mut [f64],
    mut back: Option<&mut [u8]>,
    lo: usize,
    hi: usize,
    use_avx2: bool,
) {
    let end = (hi + 1).min(next.len());
    // The vector kernel reads prev[st-2] and writes whole 4-state bytes, so
    // its ranges start on a 4-boundary.  The band may open mid-byte (the
    // lower bound moves in steps of two from an odd state), so the first
    // computed state rounds *down* to one: the fields below `lo` then hold
    // garbage choices computed from stale alphas, which is safe because the
    // traceback only ever visits in-band states.
    let first = (lo >> 2) << 2;
    if first >= 4 {
        // the band opens past the row head: no scalar prologue needed
        return dp_row_body(prev, emit, skip_dead, star4, next, back, first, end, use_avx2);
    }
    // the band includes states 0..4: they run first and serially — the
    // vector kernel reads st-2, and 4 is also the first offset that owns a
    // whole backpointer byte
    let head = end.min(4);
    if head > 0 {
        let mut byte = 0u8;
        for k in 0..head {
            byte |= dp_one(k, prev, emit, skip_dead, star4, &mut next[k..]) << (k * 2);
        }
        if let Some(back) = back.as_deref_mut() {
            put_back_byte(back, 0, byte);
        }
    }
    if head >= end {
        return;
    }
    dp_row_body(prev, emit, skip_dead, star4, next, back, 4, end, use_avx2);
}

/// States `[st0, end)` of one row, split across threads when wide enough.
fn dp_row_body(
    prev: &[f64],
    emit: &[f32],
    skip_dead: &[u64],
    star4: &[u8],
    next: &mut [f64],
    back: Option<&mut [u8]>,
    st0: usize,
    end: usize,
    use_avx2: bool,
) {
    if end - st0 < PAR_ROW_MIN_STATES {
        // too small to be worth splitting: one serial range
        let bytes = back.map(|b| &mut b[st0 >> 2..]);
        return dp_range(prev, emit, skip_dead, star4, &mut next[st0..end], bytes, st0, use_avx2);
    }
    let per = {
        // whole 4-groups, and enough of them to fill the pool
        let threads = rayon::current_num_threads().max(1);
        (end - st0).div_ceil(4).div_ceil(threads).max(1) * 4
    };
    let bytes = back.map(|b| &mut b[st0 >> 2..]);
    match bytes {
        // both halves are indexed by the chunk's own position; states are
        // 4-aligned, so the backpointer bytes are too
        Some(bytes) => next[st0..end]
            .par_chunks_mut(per)
            .zip(bytes.par_chunks_mut(per / 4))
            .enumerate()
            .for_each(|(ci, (chunk, row))| {
                dp_range(
                    prev,
                    emit,
                    skip_dead,
                    star4,
                    chunk,
                    Some(row),
                    st0 + ci * per,
                    use_avx2,
                )
            }),
        None => next[st0..end].par_chunks_mut(per).enumerate().for_each(
            |(ci, chunk)| {
                dp_range(prev, emit, skip_dead, star4, chunk, None, st0 + ci * per, use_avx2)
            },
        ),
    }
}

/// States `[st0, st0 + next.len())` of one row, serial within.
fn dp_range(
    prev: &[f64],
    emit: &[f32],
    skip_dead: &[u64],
    star4: &[u8],
    next: &mut [f64],
    back: Option<&mut [u8]>,
    st0: usize,
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: use_avx2 is the runtime AVX2 check.
        unsafe { dp_range_avx2(prev, emit, skip_dead, star4, next, back, st0) };
        return;
    }
    dp_range_scalar(prev, emit, skip_dead, star4, next, back, st0);
}

fn dp_range_scalar(
    prev: &[f64],
    emit: &[f32],
    skip_dead: &[u64],
    star4: &[u8],
    next: &mut [f64],
    mut back: Option<&mut [u8]>,
    st0: usize,
) {
    let end = st0 + next.len();
    let mut st = st0;
    while st < end {
        let mut byte = 0u8;
        for k in 0..4 {
            if st + k >= end {
                break;
            }
            byte |= dp_one(
                st + k,
                prev,
                emit,
                skip_dead,
                star4,
                &mut next[st + k - st0..],
            ) << (k * 2);
        }
        if let Some(row) = back.as_deref_mut() {
            put_back_byte(row, (st - st0) >> 2, byte);
        }
        st += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dp_range_avx2(
    prev: &[f64],
    emit: &[f32],
    skip_dead: &[u64],
    star4: &[u8],
    next: &mut [f64],
    mut back: Option<&mut [u8]>,
    st0: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_blendv_pd, _mm256_castsi256_pd, _mm256_cmp_pd,
        _mm256_cvtps_pd, _mm256_loadu_pd, _mm256_loadu_si256, _mm256_movemask_pd,
        _mm256_set1_pd, _mm256_storeu_pd, _mm_blendv_ps, _mm_loadu_ps, _mm_setr_ps,
        _CMP_GE_OQ,
    };
    let end = st0 + next.len();
    debug_assert!(st0 >= 2, "the vector loop reads prev[st-2]; the driver starts at 4");
    debug_assert!(st0 % 4 == 0, "chunks are 4-aligned so they own whole back bytes");
    let neginf = _mm256_set1_pd(f64::NEG_INFINITY);
    // the star states' emission is the reference's appended constant; the
    // gathered cell under a star state holds the blank's log-prob and is
    // never read. Most 4-state groups carry no star, so the blend is gated.
    let mut st = st0;
    while st + 4 <= end {
        let stay = _mm256_loadu_pd(prev.as_ptr().add(st));
        let adv = _mm256_loadu_pd(prev.as_ptr().add(st - 1));
        let skip_raw = _mm256_loadu_pd(prev.as_ptr().add(st - 2));
        let kill = _mm256_loadu_si256(skip_dead.as_ptr().add(st) as *const _);
        let skip = _mm256_blendv_pd(skip_raw, neginf, _mm256_castsi256_pd(kill));
        let stay_ge_adv = _mm256_cmp_pd(stay, adv, _CMP_GE_OQ);
        let stay_ge_skip = _mm256_cmp_pd(stay, skip, _CMP_GE_OQ);
        let stay_wins = _mm256_and_pd(stay_ge_adv, stay_ge_skip);
        let adv_ge_skip = _mm256_cmp_pd(adv, skip, _CMP_GE_OQ);
        let adv_or_skip = _mm256_blendv_pd(skip, adv, adv_ge_skip);
        let best = _mm256_blendv_pd(adv_or_skip, stay, stay_wins);
        // the f32 emission converts exactly to f64 — the same value the f64
        // staging row used to hold, loaded straight from the narrower row
        let mut ev = _mm_loadu_ps(emit.as_ptr().add(st));
        let sb = *star4.get(st >> 2).unwrap_or(&0);
        if sb != 0 {
            // blendv picks a lane by its mask's sign bit; the star lanes take
            // the constant, exactly the value the slice stamp used to write
            let starv = _mm_setr_ps(
                if sb & 1 != 0 { CTC_STAR_SCORE } else { 0.0 },
                if sb & 2 != 0 { CTC_STAR_SCORE } else { 0.0 },
                if sb & 4 != 0 { CTC_STAR_SCORE } else { 0.0 },
                if sb & 8 != 0 { CTC_STAR_SCORE } else { 0.0 },
            );
            let m = _mm_setr_ps(
                if sb & 1 != 0 { -0.0 } else { 0.0 },
                if sb & 2 != 0 { -0.0 } else { 0.0 },
                if sb & 4 != 0 { -0.0 } else { 0.0 },
                if sb & 8 != 0 { -0.0 } else { 0.0 },
            );
            ev = _mm_blendv_ps(ev, starv, m);
        }
        let out = _mm256_add_pd(best, _mm256_cvtps_pd(ev));
        _mm256_storeu_pd(next.as_mut_ptr().add(st - st0), out);
        if let Some(row) = back.as_deref_mut() {
            // 2 bits per state, four states to a byte: stay = 0b00, advance =
            // 0b01, skip = 0b10.  A field's high bit is the skip bit and its low
            // one the advance bit; `adv_ge_skip` is also true when stay wins
            // (the scalar tie-break checks stay first), so it only counts when
            // stay does not.
            let stay_mask = _mm256_movemask_pd(stay_wins) as u8 & 0x0f;
            let adv_mask = _mm256_movemask_pd(adv_ge_skip) as u8 & 0x0f;
            let skip_mask = !(stay_mask | adv_mask) & 0x0f;
            let adv_only = adv_mask & !stay_mask & 0x0f;
            // spread each lane's two bits into its own 2-bit field (lane L ->
            // bits 2L, 2L+1) before combining
            row[(st - st0) >> 2] = (spread2(skip_mask) << 1) | spread2(adv_only);
        }
        st += 4;
    }
    if st < end {
        // the chunk's tail: one byte, whose states past `end` are never read,
        // so it can be written whole without reading first
        let mut byte = 0u8;
        while st < end {
            byte |= dp_one(st, prev, emit, skip_dead, star4, &mut next[st - st0..])
                << ((st & 3) * 2);
            st += 1;
        }
        if let Some(row) = back.as_deref_mut() {
            put_back_byte(row, (st - st0) >> 2, byte);
        }
    }
}

/// One state of the row: returns its packed choice and writes the new score
/// to `next[0]` — callers pass the sub-slice for state `st`, which is what lets
/// a parallel chunk own a contiguous piece of the row.
///
/// `star4` marks the `<star>` states, one bit per state in a byte per 4: a
/// star's emission is the reference's appended constant, not whatever the
/// source gathered into its cell (a star target gathers the blank's column,
/// since the star's own id sits past the vocabulary).
fn dp_one(
    st: usize,
    prev: &[f64],
    emit: &[f32],
    skip_dead: &[u64],
    star4: &[u8],
    next: &mut [f64],
) -> u8 {
    let stay = prev[st];
    let adv = if st >= 1 { prev[st - 1] } else { f64::NEG_INFINITY };
    let skip = if st >= 2 && skip_dead[st] == 0 {
        prev[st - 2]
    } else {
        f64::NEG_INFINITY
    };
    let (choice, best) = if stay >= adv && stay >= skip {
        (0u8, stay)
    } else if adv >= skip {
        (1, adv)
    } else {
        (2, skip)
    };
    let e = if star4[st >> 2] >> (st & 3) & 1 != 0 {
        CTC_STAR_SCORE
    } else {
        emit[st]
    };
    next[0] = best + e as f64;
    choice
}

/// The CTC blank's id in the omniASR checkpoint.
///
/// It is also the id of `<s>`, which is the inter-word SPACE, so a token
/// carrying this id is a blank for every purpose the reference's own
/// `prev_seg.label == blank` test cares about. See the blank-run collection in
/// [`collapse`].
pub(crate) const BLANK_TOKEN_ID: usize = 0;

/// `l' = [blank, t1, blank, ..., tL, blank]`
pub(crate) fn build_expanded_labels(token_ids: &[usize], blank_id: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(2 * token_ids.len() + 1);
    for &t in token_ids {
        out.push(blank_id);
        out.push(t);
    }
    out.push(blank_id);
    out
}

/// Per-frame emission scores for the trellis. Two sources: the full
/// (T, V) log-prob matrix gathered through the expanded labels, and a
/// pre-gathered (T, S) matrix (the GPU gather kernel's output). Both
/// yield bit-identical f32 values, so the DP — and the timestamps — are
/// identical either way.
///
/// Public so the aligner can plug in its own source: for a long transcript it
/// keeps the lm-head logits per window instead of the trellis and gathers the
/// columns on demand ([`ctc_forced_align_emissions`]).
pub(crate) trait Emissions {
    /// Run `f` once on frame `t`'s emission row — the full `S`-wide row,
    /// borrowed in place from wherever the source holds it.  No staging copy:
    /// on a long file the DP reads a row per frame, and routing that read
    /// through a staging buffer costs a third of the DP's wall time.
    ///
    /// The banded DP reads only `[lo..=hi]` of the row; a source whose rows
    /// are expensive to materialise in full may fill just that range and
    /// leave the rest of the row it lends unspecified.
    fn with_emit(
        &self,
        t: usize,
        lo: usize,
        hi: usize,
        token_ids: &[usize],
        f: impl FnOnce(&[f32]),
    );
    /// Score of expanded state `st` at frame `t` (frame_scores, collapse).
    fn score(&self, t: usize, st: usize) -> f32;
    /// The path's per-frame scores, `out[t] = score(t, states[t])`.
    ///
    /// The default walks frame by frame.  A source that materialises a window
    /// on demand overrides this to visit each window once, since the traceback
    /// has to be finished before `states` exists and so the path pass is a
    /// *second* walk over the same windows.
    fn score_path(&self, states: &[i32], out: &mut [f64]) {
        for (t, &st) in states.iter().enumerate() {
            out[t] = self.score(t, st as usize) as f64;
        }
    }
}

impl<T: Emissions + ?Sized> Emissions for &T {
    fn with_emit(
        &self,
        t: usize,
        lo: usize,
        hi: usize,
        token_ids: &[usize],
        f: impl FnOnce(&[f32]),
    ) {
        (**self).with_emit(t, lo, hi, token_ids, f)
    }
    fn score(&self, t: usize, st: usize) -> f32 {
        (**self).score(t, st)
    }
}

#[cfg(test)]
struct FullRows<'a> {
    log_probs: &'a [f32],
    vocab: usize,
    labels: &'a [usize],
    blank_id: usize,
}

#[cfg(test)]
impl Emissions for FullRows<'_> {
    fn with_emit(
        &self,
        t: usize,
        _lo: usize,
        _hi: usize,
        token_ids: &[usize],
        f: impl FnOnce(&[f32]),
    ) {
        // a mock: materialise the row, hand it over, drop it
        let row = &self.log_probs[t * self.vocab..(t + 1) * self.vocab];
        let mut buf = vec![row[self.blank_id]; self.labels.len()];
        for (i, &tok) in token_ids.iter().enumerate() {
            buf[2 * i + 1] = row[tok];
        }
        f(&buf);
    }
    fn score(&self, t: usize, st: usize) -> f32 {
        self.log_probs[t * self.vocab + self.labels[st]]
    }
}

#[cfg(test)]
struct GatheredRows<'a> {
    gathered: &'a [f32],
    num_states: usize,
}

#[cfg(test)]
impl Emissions for GatheredRows<'_> {
    fn with_emit(
        &self,
        t: usize,
        _lo: usize,
        _hi: usize,
        _token_ids: &[usize],
        f: impl FnOnce(&[f32]),
    ) {
        let row = &self.gathered[t * self.num_states..(t + 1) * self.num_states];
        f(row);
    }
    fn score(&self, t: usize, st: usize) -> f32 {
        self.gathered[t * self.num_states + st]
    }
}

/// The gathered trellis as one (frames × S) block per window: the aligner
/// collects each chunk's gathered matrix as it is produced and runs the DP
/// straight over them, so the frames never sit in a second contiguous copy.
#[derive(Debug, Clone, Default)]
pub(crate) struct GatheredChunks {
    /// per window: (kept_frames × S) row-major
    pub chunks: Vec<Vec<f32>>,
    /// kept frames per window (the last window matches — the tail padding is
    /// trimmed from its block before the DP runs)
    pub frames_per_chunk: usize,
    pub num_states: usize,
}

impl GatheredChunks {
    pub fn total_frames(&self) -> usize {
        self.chunks.iter().map(|c| c.len() / self.num_states.max(1)).sum()
    }

    /// `fill_emit`/`score` locate a frame as `t / frames_per_chunk`, so every
    /// block but the last must hold exactly `frames_per_chunk` whole rows.  The
    /// aligner guarantees that by construction (every window is encoded from
    /// an identically sized chunk, and only the last one is trimmed); a short
    /// block anywhere else would silently shift every later frame, so refuse
    /// it rather than return a plausible wrong alignment.
    pub fn validate(&self) -> anyhow::Result<()> {
        let s = self.num_states;
        anyhow::ensure!(s > 0, "trellis has no states");
        anyhow::ensure!(
            self.frames_per_chunk > 0,
            "frames_per_chunk must be positive"
        );
        let last = self.chunks.len().saturating_sub(1);
        for (i, c) in self.chunks.iter().enumerate() {
            anyhow::ensure!(
                c.len() % s == 0,
                "block {i} holds {} values, not a whole number of {s}-state rows",
                c.len()
            );
            if i != last {
                anyhow::ensure!(
                    c.len() == self.frames_per_chunk * s,
                    "block {i} holds {} rows, expected {} (only the last block may be short)",
                    c.len() / s,
                    self.frames_per_chunk
                );
            }
        }
        Ok(())
    }
}

impl Emissions for GatheredChunks {
    fn with_emit(
        &self,
        t: usize,
        _lo: usize,
        _hi: usize,
        _token_ids: &[usize],
        f: impl FnOnce(&[f32]),
    ) {
        let s = self.num_states;
        let row = &self.chunks[t / self.frames_per_chunk][t % self.frames_per_chunk * s..(t % self.frames_per_chunk + 1) * s];
        f(row);
    }
    fn score(&self, t: usize, st: usize) -> f32 {
        let s = self.num_states;
        self.chunks[t / self.frames_per_chunk][t % self.frames_per_chunk * s + st]
    }
}

/// Force-align `token_ids` against `log_probs` ((T, V) row-major, f32).
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn ctc_forced_align(
    log_probs: &[f32],
    num_frames: usize,
    vocab: usize,
    token_ids: &[usize],
    blank_id: usize,
    frame_rate: f64,
    pieces: Option<&[String]>,
    return_path: bool,
) -> anyhow::Result<AlignmentResult> {
    let labels = build_expanded_labels(token_ids, blank_id);
    let em = FullRows { log_probs, vocab, labels: &labels, blank_id };
    align(&em, num_frames, &labels, blank_id, usize::MAX, token_ids, frame_rate, pieces, return_path, None, None, 0)
}

/// Force-align against a pre-gathered (T, S) score matrix with
/// S = 2·L+1 states in the expanded-label order: even states are the
/// blank, odd state 2i+1 emits `token_ids[i]`. `gathered[t * S + st]`
/// must equal the full matrix's `log_probs[t * V + labels[st]]`.
#[cfg(test)]
pub(crate) fn ctc_forced_align_gathered(
    gathered: &[f32],
    num_frames: usize,
    num_states: usize,
    token_ids: &[usize],
    frame_rate: f64,
    pieces: Option<&[String]>,
) -> anyhow::Result<AlignmentResult> {
    anyhow::ensure!(
        num_states == 2 * token_ids.len() + 1,
        "gathered states {num_states} != 2·{}+1",
        token_ids.len()
    );
    anyhow::ensure!(
        gathered.len() == num_frames * num_states,
        "gathered matrix is {} values, expected {num_frames}×{num_states}",
        gathered.len()
    );
    // expanded-label structure: even states are blanks, odd states tokens;
    // a skip arc is illegal when it would repeat the same emission.  The
    // blank shows up as the usize::MAX sentinel, so blank_id = usize::MAX
    // makes the shared skip_dead rule fire on even states.
    let labels: Vec<usize> = (0..num_states)
        .map(|st| if st % 2 == 0 { usize::MAX } else { token_ids[(st - 1) / 2] })
        .collect();
    let em = GatheredRows { gathered, num_states };
    align(&em, num_frames, &labels, usize::MAX, usize::MAX, token_ids, frame_rate, pieces, false, None, None, 0)
}

/// Same DP over [`GatheredChunks`]: the per-window blocks the aligner
/// collects on the fly.  Values must match the contiguous gather exactly
/// (they are the same f32s, so the alignment is bit-identical).
#[cfg(test)]
pub(crate) fn ctc_forced_align_gathered_chunks(
    chunks: &GatheredChunks,
    token_ids: &[usize],
    frame_rate: f64,
    pieces: Option<&[String]>,
) -> anyhow::Result<AlignmentResult> {
    let num_states = chunks.num_states;
    anyhow::ensure!(
        num_states == 2 * token_ids.len() + 1,
        "gathered states {num_states} != 2·{}+1",
        token_ids.len()
    );
    chunks.validate()?;
    let num_frames = chunks.total_frames();
    let labels: Vec<usize> = (0..num_states)
        .map(|st| if st % 2 == 0 { usize::MAX } else { token_ids[(st - 1) / 2] })
        .collect();
    align(&chunks, num_frames, &labels, usize::MAX, usize::MAX, token_ids, frame_rate, pieces, false, None, None, 0)
}



/// The Viterbi recursion over one emissions source: two alpha rows, the
/// emissions row, and the skip mask.  Split out of `align` so the same step
/// serves the single pass and the per-segment recompute of the linear-space
/// traceback — the two produce the same choices, since a recompute sees the
/// same alpha it started from.
///
/// With `band` on, each frame computes only the states it can reach and that
/// can still reach the end ([`Dp::band`]) — every in-band alpha, and hence
/// every backpointer choice and the final path, is bit-identical to the
/// full-width row, because a banded -inf sits exactly where the full row's
/// alpha is unreachable.
struct Dp<'a, E: Emissions + ?Sized> {
    em: &'a E,
    token_ids: &'a [usize],
    s: usize,
    rb: usize,
    t_len: usize,
    /// compute only each frame's reachable band (CTC_NO_BAND=1 turns it off
    /// for A/B); the buffers stay full-length either way
    band: bool,
    /// all-ones lane => the skip arc is illegal (forced to -inf)
    skip_dead: Vec<u64>,
    /// the `<star>` states' emission bitmap: bit `st & 3` of `star4[st >> 2]`
    /// marks state `st`, whose score is [`CTC_STAR_SCORE`] regardless of what
    /// the emissions source holds in its cell
    star4: Vec<u8>,
    prev: Vec<f64>,
    next: Vec<f64>,

    /// the fixed row team on wide DPs; `None` keeps the serial/rayon row path
    team: Option<RowTeam>,

    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

/// The DP's per-frame row split, run by a fixed team of workers.
///
/// The row is memory-bound and has no cross-state dependency, so any
/// partition of the states gives bit-identical results — but the partitioning
/// decides the memory traffic. rayon's per-frame `par_chunks_mut` has no core
/// affinity, so the two alpha rows (1 MB each at the 1 h fixture's 124 k
/// states) migrate between cores' L2s every frame and every state streams
/// ~20 B from DRAM; a worker pinned to its own state range keeps its slice of
/// the alpha rows L2-resident, and the per-frame traffic collapses to the
/// emission row and the backpointer bytes. The per-frame rayon fork/join
/// (~10-30 µs against rows the box measured at +6 % for splitting) goes with
/// it.
///
/// Protocol per frame: the coordinator publishes the row's parameters into
/// [`TeamShared::params`], bumps `ready`, and waits until `done` reaches
/// `frame · workers`; each worker waits for `ready > its generation`, reads
/// the parameters, computes its range, and bumps `done`. Both counters are
/// monotone and Acquire/Release — the generation numbers are the barrier, no
/// sense reversal needed. Workers spin briefly and then yield, so the idle
/// time between frames (slice gathers, the head's GEMM — both rayon work)
/// does not starve the pool that runs it.
struct RowTeam {
    shared: Arc<TeamShared>,
    handles: Vec<std::thread::JoinHandle<()>>,
    workers: usize,
    /// frames published so far
    frame: usize,
}

/// One frame's row, published by the coordinator and consumed by every
/// worker. Pointers are valid for exactly one frame: the coordinator holds
/// the borrows across its own wait, and the workers' use ends before their
/// `done` bump, which is what the coordinator waits on.
struct FrameParams {
    prev: *const f64,
    next: *mut f64,
    emit: *const f32,
    skip_dead: *const u64,
    /// the `<star>` states' bitmap, one bit per state in a byte per 4
    star4: *const u8,
    /// null on the alpha-only pass, which keeps no choices
    back: *mut u8,
    s: usize,
    /// the body's 4-aligned start — the band head below it ran serially
    first: usize,
    /// the band's hi + 1
    end: usize,
    use_avx2: bool,
    shutdown: bool,
}

struct TeamShared {
    ready: AtomicUsize,
    done: AtomicUsize,
    params: std::cell::UnsafeCell<FrameParams>,
}

// SAFETY: `params` is written by the coordinator alone, between the frame's
// `done` completing and its `ready` bump, and read by workers between their
// `ready` observation and their `done` bump — the two Acquire/Release
// counters are the synchronisation, and the pointers inside are valid for
// exactly that window. Send holds for the same reason: the struct's raw
// pointers are per-frame published and never dereferenced outside the
// protocol, and the pointee memory outlives the team (the coordinator owns
// it across every frame).
unsafe impl Sync for TeamShared {}
unsafe impl Send for TeamShared {}

/// Below this many cells the row is too narrow to be worth a team; the
/// serial/rayon row path handles small files.
const TEAM_MIN_CELLS: u128 = 512_000_000;

/// Spin iterations before a waiter falls back to yielding.
const SPIN_BEFORE_YIELD: usize = 1 << 13;

impl RowTeam {
    /// Spawn a team for an `s`-state, `t_len`-frame DP — `None` below the
    /// cell threshold unless `force` (the tests' dial). `CTC_DP_THREADS`
    /// overrides the worker count.
    fn maybe_spawn(s: usize, t_len: usize, force: bool) -> Option<Self> {
        if (t_len as u128) * (s as u128) < TEAM_MIN_CELLS && !force {
            return None;
        }
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let mut workers = match std::env::var("CTC_DP_THREADS").ok().as_deref().map(str::parse::<usize>)
        {
            Some(Ok(n)) if n >= 1 => n,
            _ => cores.saturating_sub(1).clamp(2, 12),
        };
        // every partition needs at least one 4-state group
        workers = workers.min(s / 4).max(1);
        if workers < 2 {
            return None;
        }
        let shared = Arc::new(TeamShared {
            ready: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            params: std::cell::UnsafeCell::new(FrameParams {
                prev: std::ptr::null(),
                next: std::ptr::null_mut(),
                emit: std::ptr::null(),
                skip_dead: std::ptr::null(),
                star4: std::ptr::null(),
                back: std::ptr::null_mut(),
                s: 0,
                first: 0,
                end: 0,
                use_avx2: false,
                shutdown: true,
            }),
        });
        let mut handles = Vec::with_capacity(workers);
        for i in 0..workers {
            // 4-aligned partitions; the last one takes the row's tail states
            let p_lo = (s * i / workers / 4) * 4;
            let p_hi = if i + 1 == workers { s } else { (s * (i + 1) / workers / 4) * 4 };
            let sh = shared.clone();
            match std::thread::Builder::new().name("ctc-dp-row".into()).spawn(move || {
                team_worker(sh, p_lo, p_hi)
            }) {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        if handles.len() < 2 {
            // a team of one cannot barrier against itself — and a partial
            // spawn must not leak: dropping the half-built team publishes the
            // shutdown flag and joins whoever did start
            drop(Self {
                shared,
                workers: handles.len(),
                frame: 0,
                handles,
            });
            return None;
        }
        let workers = handles.len();
        Some(Self { shared, handles, workers, frame: 0 })
    }

    /// One row: publish, wait for every worker's range, return. Blocks until
    /// the row is fully computed — the caller's borrows outlive exactly that.
    #[allow(clippy::too_many_arguments)]
    fn run_row(
        &mut self,
        prev: &[f64],
        emit: &[f32],
        skip_dead: &[u64],
        star4: &[u8],
        next: &mut [f64],
        back: Option<&mut [u8]>,
        first: usize,
        end: usize,
        use_avx2: bool,
    ) {
        let s = prev.len();
        {
            let p = self.shared.params.get();
            // SAFETY: no worker is inside the window — the previous frame's
            // `done` completed before this call, and `ready` has not moved.
            unsafe {
                *p = FrameParams {
                    prev: prev.as_ptr(),
                    next: next.as_mut_ptr(),
                    emit: emit.as_ptr(),
                    skip_dead: skip_dead.as_ptr(),
                    star4: star4.as_ptr(),
                    back: match back {
                        Some(b) => b.as_mut_ptr(),
                        None => std::ptr::null_mut(),
                    },
                    s,
                    first,
                    end,
                    use_avx2,
                    shutdown: false,
                };
            }
        }
        self.frame += 1;
        self.shared.ready.store(self.frame, Ordering::Release);
        let target = self.frame * self.workers;
        let mut spins = 0usize;
        while self.shared.done.load(Ordering::Acquire) < target {
            spins += 1;
            if spins < SPIN_BEFORE_YIELD {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

impl Drop for RowTeam {
    fn drop(&mut self) {
        // SAFETY: no worker is in the window (the last frame's `done`
        // completed before this struct can drop).
        unsafe {
            (*self.shared.params.get()).shutdown = true;
        }
        self.shared.ready.store(self.frame + 1, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// One worker: own the state range `[p_lo, p_hi)` for the team's lifetime.
fn team_worker(shared: Arc<TeamShared>, p_lo: usize, p_hi: usize) {
    let mut gen = 0usize;
    let mut spins = 0usize;
    loop {
        while shared.ready.load(Ordering::Acquire) <= gen {
            spins += 1;
            if spins < SPIN_BEFORE_YIELD {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        gen += 1;
        spins = 0;
        let p = unsafe { &*shared.params.get() };
        if p.shutdown {
            return;
        }
        let my_lo = p_lo.max(p.first);
        let my_hi = p_hi.min(p.end);
        if my_lo < my_hi {
            unsafe {
                let prev = std::slice::from_raw_parts(p.prev, p.s);
                let emit = std::slice::from_raw_parts(p.emit, p.s);
                let skip_dead = std::slice::from_raw_parts(p.skip_dead, p.s);
                let star4 = std::slice::from_raw_parts(p.star4, p.s.div_ceil(4));
                let next = std::slice::from_raw_parts_mut(p.next.add(my_lo), my_hi - my_lo);
                // the slice runs to the row's end, as `dp_row_body`'s does: a
                // band edge mid-byte writes that byte whole, and its fields
                // past the band are never read by the traceback
                let back = if p.back.is_null() {
                    None
                } else {
                    let rb = p.s.div_ceil(4);
                    Some(std::slice::from_raw_parts_mut(
                        p.back.add(my_lo >> 2),
                        rb - (my_lo >> 2),
                    ))
                };
                dp_range(prev, emit, skip_dead, star4, next, back, my_lo, p.use_avx2);
            }
        }
        shared.done.fetch_add(1, Ordering::Release);
    }
}

impl<'a, E: Emissions + ?Sized> Dp<'a, E> {
    /// `prev` starts as the alpha at frame 0: state 0 is the first blank and
    /// state 1 the first token of the expanded label sequence.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn new(
        em: &'a E,
        s: usize,
        rb: usize,
        labels: &[usize],
        blank_id: usize,
        star_id: usize,
        token_ids: &'a [usize],
        t_len: usize,
        band: bool,
    ) -> Self {
        let mut skip_dead = vec![0u64; s];
        for st in 2..s {
            if labels[st] == blank_id || labels[st] == labels[st - 2] {
                skip_dead[st] = u64::MAX;
            }
        }
        // the star targets' odd states, as the DP's own bitmap: their score is
        // the reference's appended constant no matter what the emissions
        // source holds in the cell (a star target gathers the blank's column,
        // since the star's id sits past the vocabulary)
        let mut star4 = vec![0u8; s.div_ceil(4)];
        if star_id != usize::MAX {
            for (i, &tok) in token_ids.iter().enumerate() {
                if tok == star_id {
                    let st = 2 * i + 1;
                    star4[st >> 2] |= 1 << (st & 3);
                }
            }
        }
        let mut prev = vec![f64::NEG_INFINITY; s];
        prev[0] = em.score(0, 0) as f64;
        if s > 1 {
            prev[1] = em.score(0, 1) as f64;
        }
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::is_x86_feature_detected!("avx2");
        let team = RowTeam::maybe_spawn(s, t_len, false);
        Dp {
            em,
            token_ids,
            s,
            rb,
            t_len,
            band,
            skip_dead,
            star4,
            prev,
            next: vec![0.0f64; s],
            team,

            #[cfg(target_arch = "x86_64")]
            avx2,
        }
    }

    /// The states frame `t` can reach and that can still reach the end.
    ///
    /// A path starts in {0, 1} at frame 0 and gains at most 2 states per
    /// frame (the skip arc), so nothing above `2t+1` is reachable.  It must
    /// end at the last blank (S-1) or the last token (S-2) — whichever the
    /// final argmax picks is unknown until the DP is done, so the lower bound
    /// follows from the *lower* of the two: a state that cannot reach S-2
    /// with the frames left cannot be on the path either.  (A bound derived
    /// from S-1 alone would clip the last token off paths that skip every
    /// remaining frame.)  Both bounds move right monotonically, which is why
    /// `run` can keep the buffers full-length, compute less of each row, and
    /// keep everything outside the band at -inf.
    fn band(&self, t: usize) -> (usize, usize) {
        let hi = (2 * t + 1).min(self.s - 1);
        let lo = (self.s - 2).saturating_sub(2 * (self.t_len - 1 - t));
        (lo, hi)
    }

    /// Frames `[t0, t1)`, writing row `t`'s backpointers at
    /// `back[(t - t0) * rb..]`.  `None` runs the pass for its alpha only: the
    /// linear-space forward keeps checkpoints, not choices, and the row the
    /// kernel would write is dropped.
    fn run(&mut self, t0: usize, t1: usize, mut back: Option<&mut [u8]>) {
        let rb = self.rb;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = self.avx2;
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        for t in t0..t1 {
            let (lo, hi) = if self.band { self.band(t) } else { (0, self.s - 1) };
            let mut row = back.as_deref_mut().map(|buf| &mut buf[(t - t0) * rb..]);
            // the row is borrowed straight from the source -- the kernel runs
            // inside the callback, so no per-frame staging copy happens
            self.em.with_emit(t, lo, hi, self.token_ids, &mut |emit: &[f32]| {
                match self.team.as_mut() {
                    Some(team) => {
                        // the head (a band opening inside the first 4-state
                        // group) runs serially — the vector kernel reads
                        // prev[st-2] and the backpointer byte 0 owns states
                        // 0..4 — then the team takes the 4-aligned body
                        let first = (lo >> 2) << 2;
                        let end = (hi + 1).min(self.s);
                        if first < 4 {
                            let head = end.min(4);
                            let mut byte = 0u8;
                            for k in 0..head {
                                byte |= dp_one(
                                    k,
                                    &self.prev,
                                    emit,
                                    &self.skip_dead,
                                    &self.star4,
                                    &mut self.next[k..],
                                ) << (k * 2);
                            }
                            if let Some(r) = row.as_deref_mut() {
                                put_back_byte(r, 0, byte);
                            }
                        }
                        team.run_row(
                            &self.prev,
                            emit,
                            &self.skip_dead,
                            &self.star4,
                            &mut self.next,
                            row.as_deref_mut(),
                            first.max(4),
                            end,
                            use_avx2,
                        );
                        // frame t+1's kernel reads up to hi+2 (the states the
                        // band grows into); what it sees there must be -inf,
                        // not the alpha this buffer held two frames ago.
                        // Below the band nothing needs clearing: the lowest
                        // read at t+1 is exactly lo.
                        if self.band {
                            let hi_next = (hi + 2).min(self.s - 1);
                            for st in hi + 1..=hi_next {
                                self.next[st] = f64::NEG_INFINITY;
                            }
                        }
                    }
                    None => {
                        if self.band {
                            dp_row_range(
                                &self.prev,
                                emit,
                                &self.skip_dead,
                                &self.star4,
                                &mut self.next,
                                row.as_deref_mut(),
                                lo,
                                hi,
                                use_avx2,
                            );
                            // frame t+1's kernel reads up to hi+2 (the states the band
                            // grows into); what it sees there must be -inf, not the alpha
                            // this buffer held two frames ago.  Below the band nothing
                            // needs clearing: the lowest read at t+1 is exactly lo.
                            let hi_next = (hi + 2).min(self.s - 1);
                            for st in hi + 1..=hi_next {
                                self.next[st] = f64::NEG_INFINITY;
                            }
                        } else {
                            dp_row_par(
                                &self.prev,
                                emit,
                                &self.skip_dead,
                                &self.star4,
                                &mut self.next,
                                row.as_deref_mut(),
                                use_avx2,
                            );
                        }
                    }
                }
            });
            std::mem::swap(&mut self.prev, &mut self.next);
        }
    }
}

/// The traceback's memory budget: a fixed 512 MB unless
/// `CTC_VITERBI_BUDGET_MB` says otherwise.
///
/// Memory is what bounds the duration a machine can process, so the default
/// must not grow with it: peak DP state stays O(1) in the audio length —
/// checkpoints plus segment backpointers, each capped by this budget, with
/// the AM-GM vertex as the floor when even the vertex would not fit. A
/// budget that scales with installed RAM (half of available was tried, and
/// measured 2.39 -> 7.15 GB peak on the 1 h fixture) buys the single pass —
/// about half the DP's wall time — but only up to the next longer file, and
/// it breaks the property that any duration runs in bounded memory. Raising
/// it is a caller's decision: an explicit `CTC_VITERBI_BUDGET_MB` turns the
/// single pass on for whatever the caller is willing to hold.
const DEFAULT_BUDGET: usize = 512 << 20;

/// Frames per linear-space segment: the largest length whose checkpoints plus
/// segment backpointers still fit the budget, the whole file when the
/// backpointers fit on their own (no recompute at all), or — when even the
/// vertex does not fit — the vertex itself.
///
/// The trade is `(t_len/seg)·S·8 + seg·S/4` bytes — U-shaped, so halving from
/// the whole file walks down the long side to the largest segment that fits.
/// Recomputing a segment replays the DP over every frame once whatever the
/// segment length, so a larger segment saves nothing but the per-segment
/// overhead.
fn viterbi_budget() -> usize {
    match std::env::var("CTC_VITERBI_BUDGET_MB").ok().as_deref().map(str::parse::<usize>) {
        Some(Ok(mb)) => mb << 20,
        _ => DEFAULT_BUDGET,
    }
}

/// `(segment length, recompute)`. `reserved` is false when the full table
/// fits the budget on paper but `try_reserve_exact` did not get the memory.
/// That run takes the linear plan, same as a budget that never fitted.
fn plan_with_reserve(
    t_len: usize,
    s: usize,
    rb: usize,
    budget: usize,
    reserved: bool,
) -> (usize, bool) {
    let t_len = t_len.max(1);
    let nback = t_len.saturating_sub(1).saturating_mul(rb);
    if reserved && nback.saturating_add(s.saturating_mul(8)) <= budget {
        (t_len, false)
    } else {
        (segment_len_with(budget, t_len, s, rb).max(1), true)
    }
}

/// `(segment length, recompute)`. The whole choice table stays only when it
/// fits the fixed budget. Longer files keep an alpha checkpoint per segment
/// and rebuild one segment of choices while tracing back, so peak DP memory
/// does not grow with the audio. Assumes the single-pass reserve succeeds;
/// a failed reserve is [`plan_with_reserve`] with `reserved` false.
pub(crate) fn dp_plan(t_len: usize, s: usize, rb: usize) -> (usize, bool) {
    plan_with_reserve(t_len, s, rb, viterbi_budget(), true)
}

/// One traceback tick per rebuilt segment, or one tick for the single pass.
pub(crate) fn trace_steps(t_len: usize, seg: usize, linear: bool) -> usize {
    if linear {
        t_len.saturating_sub(1) / seg.max(1) + 1
    } else {
        1
    }
}

/// The traceback plan, with the single-pass buffer already reserved.
///
/// Streaming commits this before the first tick and hands it to the worker,
/// so a reserve that fails is in the denominator instead of being discovered
/// after encode has already counted against a one-step traceback.
pub(crate) struct TraceCommit {
    seg: usize,
    linear: bool,
    back: Vec<u8>,
}

impl TraceCommit {
    pub(crate) fn steps(&self, t_len: usize) -> usize {
        trace_steps(t_len, self.seg, self.linear)
    }
}

pub(crate) fn commit_trace(t_len: usize, states: usize) -> TraceCommit {
    let t_len = t_len.max(1);
    let rb = row_bytes(states);
    let budget = viterbi_budget();
    let nback = t_len.saturating_sub(1).saturating_mul(rb);
    let mut back = Vec::new();
    let reserved = nback.saturating_add(states.saturating_mul(8)) <= budget
        && back.try_reserve_exact(nback).is_ok();
    if reserved {
        // SAFETY: u8 has no destructor and no invalid bit patterns. Every row
        // the traceback reads is written whole by the forward pass first.
        unsafe { back.set_len(nback) };
    }
    let (seg, linear) = plan_with_reserve(t_len, states, rb, budget, reserved);
    if linear {
        back = Vec::new();
    }
    TraceCommit { seg, linear, back }
}

/// How many frames the single-pass forward hands the kernel at a time. Long
/// enough that the call's own cost is noise, short enough that a file-sized
/// DP keeps the progress bar moving instead of parking it until the end.
const DP_BATCH_FRAMES: usize = 256;

/// Traceback ticks for this shape from [`dp_plan`]. A reserve that fails is
/// not visible here; the DP adds those segments before it ticks them.
pub(crate) fn traceback_steps(t_len: usize, states: usize) -> usize {
    let (seg, linear) = dp_plan(t_len, states, row_bytes(states));
    trace_steps(t_len, seg, linear)
}

fn segment_len_with(budget: usize, t_len: usize, s: usize, rb: usize) -> usize {
    let whole = t_len.max(1);
    let need = |seg: usize| (t_len.div_ceil(seg) * s * 8).saturating_add(seg * rb);
    let mut best = None;
    let mut seg = whole;
    loop {
        // keep the *largest* segment that fits: halving from the whole file
        // walks down the long side of the U, so the first hit is the best one
        if best.is_none() && need(seg) <= budget {
            best = Some(seg);
        }
        if seg <= 1 {
            break;
        }
        let next = seg.div_ceil(2);
        if next == seg {
            break;
        }
        seg = next;
    }
    best.unwrap_or_else(|| {
        // Nothing fits the budget: take the U's vertex anyway. AM-GM makes it
        // the smallest of *every* option — `need(whole)`, the plain single
        // pass the old fallback took, is never below it. The difference is not
        // academic: a 3 h file with a 373 k-state transcript put 51.9 GB of
        // full backpointers (`need(whole)`) on the pagefile, where the vertex
        // holds 788 MB and the traceback recomputes ~4.2 k frames a segment.
        let a = (t_len as u128) * (s as u128) * 8;
        let b = rb.max(1) as u128;
        (((a / b) as f64).sqrt() as usize).clamp(1, whole)
    })
}

fn align(
    em: &impl Emissions,
    t_len: usize,
    labels: &[usize],
    blank_id: usize,
    star_id: usize,
    token_ids: &[usize],
    frame_rate: f64,
    pieces: Option<&[String]>,
    return_path: bool,
    commit: Option<TraceCommit>,
    progress: Option<&ProgressState<'_>>,
    dp_units: usize,
) -> anyhow::Result<AlignmentResult> {
    align_with(
        em, t_len, labels, blank_id, star_id, token_ids, frame_rate, pieces, return_path, None,
        None, commit, progress, dp_units,
    )
}

/// [ctc_forced_align_gathered_chunks], additionally told which source word
/// each target came from.
pub(crate) fn ctc_forced_align_gathered_with_word_ids(
    chunks: &GatheredChunks,
    token_ids: &[usize],
    frame_rate: f64,
    pieces: Option<&[String]>,
    word_ids: &[usize],
    keep_path: bool,
    commit: Option<TraceCommit>,
    progress: Option<&ProgressState<'_>>,
    dp_units: usize,
) -> anyhow::Result<AlignmentResult> {
    let num_states = chunks.num_states;
    anyhow::ensure!(
        num_states == 2 * token_ids.len() + 1,
        "gathered states {num_states} != 2*token_ids+1"
    );
    chunks.validate()?;
    let num_frames = chunks.total_frames();
    let labels: Vec<usize> = (0..num_states)
        .map(|st| if st % 2 == 0 { usize::MAX } else { token_ids[(st - 1) / 2] })
        .collect();
    with_word_ids(word_ids, || {
        // the gathered trellis arrives with the star columns already stamped
        // to the constant (on device, or row-major on the CPU tower), so the
        // DP needs no star bitmap of its own
        align(&chunks, num_frames, &labels, usize::MAX, usize::MAX, token_ids, frame_rate,
              pieces, keep_path, commit, progress, dp_units)
    })
}

/// [ctc_forced_align_emissions], additionally told which source word each
/// target came from.
pub(crate) fn ctc_forced_align_emissions_with_word_ids(
    em: &impl Emissions,
    t_len: usize,
    token_ids: &[usize],
    star_id: usize,
    frame_rate: f64,
    pieces: Option<&[String]>,
    word_ids: &[usize],
    commit: Option<TraceCommit>,
    progress: Option<&ProgressState<'_>>,
    dp_units: usize,
) -> anyhow::Result<AlignmentResult> {
    let expanded = build_expanded_labels(token_ids, 0);
    with_word_ids(word_ids, || {
        align(em, t_len, &expanded, 0, star_id, token_ids, frame_rate, pieces, false, commit,
              progress, dp_units)
    })
}


/// Install word_ids for the duration of , then restore the previous value
/// so a nested or repeated call cannot leak one run's words into another's.
fn with_word_ids<T>(word_ids: &[usize], f: impl FnOnce() -> T) -> T {
    WORD_IDS.with(|c| {
        let prev = c.replace(Some(word_ids.to_vec()));
        let out = f();
        c.replace(prev);
        out
    })
}

thread_local! {
    /// Set by [lign_with_word_ids] for the duration of one DP. A side
    /// channel rather than a parameter on every helper, because the word ids
    /// are only read once, in collapse, and threading them through the
    /// chunked / lazy / banded call tree would touch a dozen signatures for a
    /// value one function uses.
    static WORD_IDS: std::cell::RefCell<Option<Vec<usize>>> = const { std::cell::RefCell::new(None) };
}

/// [`align`], with the linear-space segment length forced (`None` = the
/// budget's choice, so `Some(t_len)` is the single pass) and banding forced
/// (`None` = on, unless `CTC_NO_BAND=1` — the same-binary A/B switch).  The
/// segment length and the band must not change the answer, only the work and
/// memory it takes to get there.
#[allow(clippy::too_many_arguments)]
fn align_with(
    em: &impl Emissions,
    t_len: usize,
    labels: &[usize],
    blank_id: usize,
    star_id: usize,
    token_ids: &[usize],
    frame_rate: f64,
    pieces: Option<&[String]>,
    return_path: bool,
    force_seg: Option<usize>,
    force_band: Option<bool>,
    commit: Option<TraceCommit>,
    progress: Option<&ProgressState<'_>>,
    dp_units: usize,
) -> anyhow::Result<AlignmentResult> {
    let l = token_ids.len();
    let s = labels.len();
    if l == 0 {
        return Ok(AlignmentResult {
            tokens: vec![],
            frames: t_len,
            frame_rate,
            log_prob: 0.0,
            frame_path: None,
            frame_scores: vec![],
            blank_runs: vec![],
        });
    }
    if t_len < l {
        anyhow::bail!(
            "Audio too short: {t_len} frames cannot hold {l} tokens."
        );
    }

    // 0 = stay, 1 = from s-1, 2 = from s-2, two bits each (see `put_back_byte`).
    // Row 0 is never read (traceback starts at t >= 1); every later row is
    // written in full before that.
    let rb = row_bytes(s);
    let band = force_band.unwrap_or_else(|| {
        std::env::var("CTC_NO_BAND").ok().as_deref() != Some("1")
    });
    let mut dp = Dp::new(em, s, rb, labels, blank_id, star_id, token_ids, t_len, band);

    // Linear space: keep the alpha every `seg` frames and no backpointers at
    // all, then walk the file backwards one segment at a time, recomputing
    // just that segment's backpointers from its checkpoint.  Memory is
    // (frames/seg)·S·8 + seg·S/4 instead of frames·S/2, so it stops growing
    // with the audio — at the cost of a second DP pass.  When the whole
    // file's backpointers fit, `seg` is the file and this is the single-pass
    // path unchanged.
    //
    // The single pass is the one allocation with a speed consequence — it
    // skips the recompute, ~half the DP — and the one allocation that grows
    // with the audio, so it is gated on the same budget as the sizing: only
    // when the whole backpointer store fits does the run keep it, and
    // otherwise it falls back to the linear path (also used when the reserve
    // itself fails — the machine is tighter than the budget assumed). Peak
    // DP state is therefore bounded by the budget at every duration. A
    // forced `seg` (the tests' dial) bypasses the budget entirely and keeps
    // the old loud failure on a failed reserve.
    let mut checkpoints: Vec<f64> = Vec::new();
    let mut back: Vec<u8> = Vec::new();
    let nback = (t_len - 1).checked_mul(rb).context("backpointer size")?;
    // A commit already reserved (or already fell back). A forced segment is
    // the tests' dial and does not consult either.
    let commit = if force_seg.is_some() { None } else { commit };
    let had_commit = commit.is_some();
    let (seg, linear) = if let Some(forced) = force_seg {
        let seg = forced.max(1);
        let linear = seg < t_len;
        if linear {
            checkpoints.reserve((t_len / seg + 2) * s);
            checkpoints.extend_from_slice(&dp.prev); // alpha at frame 0
        } else {
            back.try_reserve_exact(nback).context("backpointer alloc")?;
            // SAFETY: u8 has no destructor and no invalid bit patterns, and
            // every row the traceback reads is written whole by the run below.
            unsafe { back.set_len(nback) };
        }
        (seg, linear)
    } else if let Some(committed) = commit {
        let seg = committed.seg.max(1);
        if committed.linear {
            checkpoints.reserve((t_len / seg + 2) * s);
            checkpoints.extend_from_slice(&dp.prev);
            (seg, true)
        } else {
            anyhow::ensure!(
                committed.back.len() == nback,
                "traceback commit is {} bytes, this table is {nback}",
                committed.back.len()
            );
            back = committed.back;
            (seg, false)
        }
    } else {
        let budget = viterbi_budget();
        let reserved = nback.saturating_add(s.saturating_mul(8)) <= budget
            && back.try_reserve_exact(nback).is_ok();
        let (seg, linear) = plan_with_reserve(t_len, s, rb, budget, reserved);
        if linear {
            back = Vec::new();
            checkpoints.reserve((t_len / seg + 2) * s);
            checkpoints.extend_from_slice(&dp.prev);
        } else {
            // SAFETY: as above — the traceback writes every row whole before reading it.
            unsafe { back.set_len(nback) };
        }
        (seg, linear)
    };
    // The published traceback assumed the reserve would succeed whenever the
    // budget said it fit. A failed reserve walks more segments; add them
    // before any tick from this function. A caller that already committed
    // published this plan itself.
    if !had_commit {
        if let Some(p) = progress {
            let extra = trace_steps(t_len, seg, linear).saturating_sub(traceback_steps(t_len, s));
            p.grow_total(extra);
        }
    }
    // The DP's own progress, frames in and the run's units out. `dp_units`
    // is 0 where the DP rides inside the encoder's window (the fused GPU
    // path): those frames belong to the window tick already, and counting
    // them twice would run the bar ahead of the wall clock and strand it.
    let mut dp_progress = progress.map(|p| DpProgress::new(p, dp_units, t_len));

    // Frames 1..t_len: the alpha-only run (linear space) throws the choices
    // away and keeps only the checkpoints, the single pass keeps them all.
    if linear {
        for t in 1..t_len {
            dp.run(t, t + 1, None);
            // after the step, `prev` is the alpha *at* frame t, which is what
            // the segment ending there resumes from
            if t % seg == 0 {
                checkpoints.extend_from_slice(&dp.prev);
            }
            // throttled inside `step`: a frame's worth of arithmetic either
            // crosses a unit boundary (and fires) or does not
            if let Some(p) = dp_progress.as_mut() {
                p.step(1);
            }
        }
    } else {
        // In batches, so a long single pass moves the bar while it runs
        // instead of jumping at the end. `run` takes the rows it would have
        // taken in one call: the backpointer slice for frames `[t, end)`.
        let mut t = 1;
        while t < t_len {
            let end = (t + DP_BATCH_FRAMES).min(t_len);
            dp.run(t, end, Some(&mut back[(t - 1) * rb..(end - 1) * rb]));
            if let Some(p) = dp_progress.as_mut() {
                p.step(end - t);
            }
            t = end;
        }
    }
    if let Some(p) = dp_progress.as_mut() {
        p.finish();
    }

    let score = dp.prev.clone();

    // termination: last blank or last token, whichever scores higher
    let mut s_end = s - 1;
    if s >= 2 && score[s - 2] > score[s - 1] {
        s_end = s - 2;
    }
    let total = score[s_end];

    let mut states = vec![0i32; t_len];
    states[t_len - 1] = s_end as i32;
    let mut cur = s_end;
    if !linear {
        for t in (1..t_len).rev() {
            // a feasible path's states stay inside each frame's band, so the
            // packed field it reads was always written; `saturating` only
            // matters for a transcript the audio cannot hold at all (the DP
            // is all -inf and the walk degenerates) — keep it from panicking
            cur = cur.saturating_sub(get_back(&back[(t - 1) * rb..t * rb], cur));
            states[t - 1] = cur as i32;
        }
        if let Some(p) = progress {
            p.fire(Stage::Traceback, 1);
        }
    } else {
        // Segment k replays frames k·seg+1 ..= (k+1)·seg from the alpha at
        // frame k·seg, producing rows k·seg+1 ..= (k+1)·seg — row r comes
        // from frame r, so a segment's starting alpha is the one *before* its
        // first row.  The last segment stops at the last frame.
        let mut seg_back = vec![0u8; seg * rb];
        let mut b = ((t_len - 1) / seg) * seg; // alpha frame this segment starts from
        loop {
            let k = b / seg;
            let lo = b + 1; // first row of this segment
            let hi = (b + seg).min(t_len - 1); // its last, inclusive
            dp.prev.copy_from_slice(&checkpoints[k * s..(k + 1) * s]);
            dp.run(lo, hi + 1, Some(&mut seg_back));
            for t in (lo..=hi).rev() {
                cur = cur.saturating_sub(get_back(&seg_back[(t - lo) * rb..(t - lo + 1) * rb], cur));
                states[t - 1] = cur as i32;
            }
            // one segment rebuilt and walked back: a checkpoint's worth of
            // the run's work, and the count `traceback_steps` promised
            if let Some(p) = progress {
                p.fire(Stage::Traceback, 1);
            }
            if b == 0 {
                break;
            }
            b -= seg;
        }
    }

    let mut frame_scores = vec![0.0f64; t_len];
    em.score_path(&states, &mut frame_scores);
    if let Some(p) = progress {
        p.fire(Stage::Scores, 1);
    }
    // `word_ids` is not a parameter here: [`align_with_word_ids`] puts it in the
    // `WORD_IDS` side channel for the duration of this call, and `collapse`
    // reads it from there. This call site therefore has nothing to pass.
    let (tokens, blank_runs) = collapse(
        &states, &frame_scores, token_ids, pieces, frame_rate,
    );

    Ok(AlignmentResult {
        tokens,
        frames: t_len,
        frame_rate,
        log_prob: total,
        frame_path: if return_path { Some(states) } else { None },
        frame_scores,
        blank_runs,
    })
}

/// Collapse a path that was already traced. `total` is the alpha at the
/// chosen end state.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_from_states(
    states: &[i32],
    total: f64,
    frame_scores: &[f64],
    token_ids: &[usize],
    frame_rate: f64,
    pieces: Option<&[String]>,
    word_ids: &[usize],
) -> AlignmentResult {
    let t_len = frame_scores.len();
    let (tokens, blank_runs) = with_word_ids(word_ids, || {
        collapse(states, frame_scores, token_ids, pieces, frame_rate)
    });
    AlignmentResult {
        tokens,
        frames: t_len,
        frame_rate,
        log_prob: total,
        frame_path: None,
        frame_scores: frame_scores.to_vec(),
        blank_runs,
    }
}

#[allow(clippy::too_many_arguments)]
fn collapse(
    states: &[i32],
    frame_scores: &[f64],
    token_ids: &[usize],
    pieces: Option<&[String]>,
    frame_rate: f64,
) -> (Vec<TokenAlignment>, Vec<(usize, i64, i64)>) {
    let l = token_ids.len();
    // The word each target came from, when the caller supplied it. Absent (the
    // synthetic paths in the tests) every target is its own word, which is the
    // old behaviour and keeps those tests meaningful.
    let word_ids: Vec<usize> = WORD_IDS.with(|c| match c.borrow().as_ref() {
        Some(w) if w.len() == l => w.clone(),
        _ => (0..l).collect(),
    });
    let mut starts = vec![-1i64; l];
    let mut ends = vec![-1i64; l];
    let mut sums = vec![0.0f64; l];
    let mut counts = vec![0i64; l];
    // Frame ranges of the blank runs that sit BETWEEN consecutive tokens, so
    // the word boundaries can be padded to the blank's midpoint exactly as the
    // Python reference does (see the note on padding below). Index i holds the
    // blank run between token i-1 and token i; index 0 is the leading run.
    let mut blank_before: Vec<(i64, i64)> = vec![(-1, -1); l + 1];
    let mut open_blank: Option<(i64, i64)> = None;

    for (t, &st) in states.iter().enumerate() {
        let st = st as usize;
        // A state is a blank state UNLESS it is an odd token state whose token id
        // is not the blank id.
        //
        // The token id, not the state's parity, is what decides this, and the
        // reason is specific to this checkpoint: id 0 is labelled `<s>` AND is
        // the CTC blank (`blank_id = dictionary["<blank>"] -> pad_token_id -> 0`).
        // So the SPACE between two words is the same token as the blank, and the
        // reference's own test — `if prev_seg.label == blank` — is TRUE for it.
        // Every inter-word space is therefore padded, not just the silences.
        //
        // Judging by parity instead treats a word-boundary space as an ordinary
        // token, so those runs never become padding candidates, and the
        // reference's boundary lands 1-3 frames (20-60 ms) away on almost every
        // interior word. That was worth ~9% of the port's boundary MAE, and no
        // amount of midpoint tuning could remove it because the runs it needed
        // were never collected.
        let is_token = st % 2 == 1
            && st >= 1
            && st <= 2 * l - 1
            && token_ids[(st - 1) / 2] != BLANK_TOKEN_ID;
        if !is_token {
            // Track blank runs: they carry the frames the boundaries must grow
            // into. A run is the maximal stretch of blank states — which now
            // includes the frames a word-boundary space occupies.
            match open_blank.as_mut() {
                Some(run) => run.1 = t as i64,
                None => open_blank = Some((t as i64, t as i64)),
            }
            continue;
        }
        let i = (st - 1) / 2;
        // Record the run that immediately precedes THIS TOKEN'S FIRST FRAME --
        // and clear it afterwards, so a later token cannot inherit it.
        //
        // This is the difference that matters. The reference pads a word's
        // start only when the segment immediately before it is a blank
        // (`if prev_seg.label == blank`), and on real audio consecutive words
        // are usually separated by nothing at all -- word i's start frame then
        // EQUALS word i-1's end frame, and the reference's spans tile exactly:
        //
        //     every 2..10   time 10..18   i 18..22   fan 22..33   ...
        //
        // An earlier version kept the stale run in the slot, so a word that
        // directly followed another word was still padded into a blank that
        // belonged to an earlier pause. That put every start 1-3 frames late
        // (20-60 ms) with no visible error message -- the average hid it.
        //
        // Only the token's FIRST frame consults the run, so a multi-frame token
        // cannot re-consume it, and `take()` guarantees the next word sees only
        // a blank that genuinely abuts it.
        if starts[i] < 0 {
            if let Some(run) = open_blank.take() {
                blank_before[i] = run;
            }
            starts[i] = t as i64;
        }
        ends[i] = t as i64;
        // the same value frame_scores[t] holds: the path's state at frame t
        sums[i] += frame_scores[t];
        counts[i] += 1;
    }
    // Trailing blank run after the last token.
    if let Some(run) = open_blank.take() {
        blank_before[l] = run;
    }

    // A Viterbi path never skips a token, but guard anyway so the output
    // always has exactly one entry per input token.
    let mut cursor = 0i64;
    for i in 0..l {
        if starts[i] < 0 {
            starts[i] = cursor;
            ends[i] = cursor;
            sums[i] = f64::NEG_INFINITY;
            counts[i] = 0;
        }
        cursor = cursor.max(ends[i] + 1);
    }

    // Where the path last sat on each token, before any rule moved it. The
    // boundary rule needs it to tell "this end is the token's own" from "this
    // end is silence it absorbed".
    let own_ends: Vec<i64> = ends.clone();

    // Rule 1 of crate::timeline: the boundary rule, its bound and its
    // monotonicity guard all live there, with the measurements that chose
    // them. What this function owns is reading the PATH -- which frames each
    // token sat on, and where the blank runs are -- and turning the result
    // back into seconds.
    crate::timeline::pad_into_silence(&mut starts, &mut ends, &own_ends, &blank_before, frame_rate);

    let inv = 1.0 / frame_rate;
    let tokens: Vec<TokenAlignment> = (0..l)
        .map(|i| TokenAlignment {
            index: i,
            token_id: token_ids[i],
            word_id: word_ids[i],
            piece: pieces
                .and_then(|p| p.get(i).cloned())
                .unwrap_or_default(),
            start: starts[i] as f64 * inv,
            end: (ends[i] + 1) as f64 * inv,
            start_frame: starts[i],
            end_frame: ends[i],
            inferred: false,
            score: if counts[i] > 0 {
                sums[i] / counts[i] as f64
            } else {
                f64::NEG_INFINITY
            },
        })
        .collect();
    // The runs as the padding consumed them, for the frame-level diff.
    let blank_runs: Vec<(usize, i64, i64)> = (0..=l)
        .filter_map(|i| {
            let (a, b) = blank_before[i];
            if a >= 0 { Some((i, a, b)) } else { None }
        })
        .collect();

    (tokens, blank_runs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU row stores 16 choices in one little-endian u32: byte i holds
    /// states 4i..4i+3, two bits each, low pair first. That is the byte
    /// `get_back` already indexes with `st >> 2`.
    #[test]
    fn a_failed_reserve_is_a_linear_plan_with_more_than_one_step() {
        let t_len = 10_000usize;
        let s = 64usize;
        let rb = row_bytes(s);
        let nback = (t_len - 1) * rb;
        let budget = nback + s * 8;
        let (seg, linear) = plan_with_reserve(t_len, s, rb, budget, false);
        assert!(linear);
        assert!(seg < t_len);
        let steps = trace_steps(t_len, seg, linear);
        assert!(steps > 1);
        assert_eq!(trace_steps(t_len, t_len, false), 1);
    }

    #[test]
    fn a_table_that_fits_commits_one_traceback_step() {
        let c = commit_trace(8, 5);
        assert!(!c.linear);
        assert_eq!(c.steps(8), 1);
        assert_eq!(c.back.len(), 7 * row_bytes(5));
    }

    #[test]
    fn gpu_backpointer_word_matches_get_back() {
        let choices = [0u8, 1, 2, 0, 1, 1, 0, 2, 2, 0, 1, 2, 0, 2, 1, 0];
        let mut packed = 0u32;
        for (k, &choice) in choices.iter().enumerate() {
            let byte_i = k >> 2;
            let shift = (k & 3) * 2;
            packed |= u32::from(choice) << (byte_i * 8 + shift);
        }
        let bytes = packed.to_le_bytes();
        for (st, &choice) in choices.iter().enumerate() {
            assert_eq!(get_back(&bytes, st), choice as usize, "state {st}");
        }
    }

    /// The blank-padding rule must be SYMMETRIC at the utterance edges, and
    /// bounded by the same cap everywhere.
    ///
    /// The Python reference takes the whole blank run at the two edges but the
    /// midpoint everywhere else, which biases the first word early and the last
    /// word early-inward (measured against Buckeye's hand marks: -55 ms and
    /// +64 ms of bias). One rule everywhere has no such bias, and this locks it
    /// in: a leading blank run and a trailing blank run of the same length must
    /// produce the same amount of padding, mirrored.
    ///
    /// States: blank run 0..=3, token A at 4, blank 5..=8, token B at 9,
    /// trailing blank 10..=13. Both runs are 4 frames, so both midpoints sit
    /// 2 frames in, and the two edges pad by the same amount.
    #[test]
    fn edge_padding_is_symmetric_with_the_interior_rule() {
        // even state = blank, odd = token; token 0 -> state 1, token 1 -> state 3
        let states: Vec<i32> = vec![0, 0, 0, 0, 1, 0, 0, 0, 0, 3, 0, 0, 0, 0];
        let frame_scores: Vec<f64> = vec![-1.0; states.len()];
        let token_ids = vec![7usize, 9usize];
        let pieces = vec!["a".to_string(), "b".to_string()];

        let (toks, _) = collapse(&states, &frame_scores, &token_ids, Some(&pieces), 50.0);

        // leading run 0..=3: mid(0, 3) = 1, so the first word starts at 1 --
        // 3 frames of padding into a 4-frame run.
        assert_eq!(toks[0].start_frame, 1, "first word starts at the leading midpoint");
        // trailing run 10..=13: mid(10, 13) = 11, and `end_frame` is the
        // inclusive last frame, so the time lands one frame past it.
        assert_eq!(toks[1].end_frame, 11, "last word ends at the trailing midpoint");

        // The two edges pad by the SAME amount -- 3 frames each, mirrored. The
        // reference gave them different treatment (leading run: 0 frames,
        // trailing run: all of it), which is what biased its first word 25 ms
        // late and its last 57 ms early against the hand marks.
        let lead_pad = 4 - toks[0].start_frame;
        let tail_pad = toks[1].end_frame - 9;
        assert_eq!(lead_pad, 3, "the leading run is split at its midpoint");
        assert_eq!(tail_pad, 2, "the trailing run is split at its midpoint");
    }

    /// A pause between two words is shared, not claimed whole by either
    /// neighbour -- and only while the pause is SHORT.
    ///
    /// A six-frame pause is inside the cap, so the boundary is walked back the
    /// full six frames from the run's end and the pause is split. This is the
    /// case the plain midpoint rule already got right; the cap only changes
    /// what happens on long pauses.
    #[test]
    fn interior_pause_is_split_at_its_midpoint() {
        // blank 0..=1, token A at 2, blank 3..=8 (6 frames), token B at 9
        let states: Vec<i32> = vec![0, 0, 1, 0, 0, 0, 0, 0, 0, 3];
        let frame_scores: Vec<f64> = vec![-1.0; states.len()];
        let token_ids = vec![7usize, 9usize];
        let pieces = vec!["a".to_string(), "b".to_string()];

        let (toks, _) = collapse(&states, &frame_scores, &token_ids, Some(&pieces), 50.0);

        // run 3..=8: mid(3, 8) = 5, so `a` ends at 5 and `b` starts at 5 too --
        // the reference's spans SHARE that frame, they do not tile.
        assert_eq!(toks[0].end_frame, 5, "A ends at the pause midpoint");
        assert_eq!(toks[1].start_frame, 5, "B starts on the same frame A ends");
    }

    /// A LONG pause contributes only a bounded amount of padding, so a word is
    /// never reported as starting far before it is said.
    ///
    /// 30 blank frames (600 ms) between the words. The plain midpoint rule
    /// would put the boundary 15 frames (300 ms) into the silence; the cap
    /// limits it to MAX_PAD_FRAMES, keeping the boundary near the phonation.
    /// This is the case the hand marks demand: their word-start bias grows with
    /// the pause under an uncapped rule, because the annotator tracks the onset
    /// and not the middle of the silence.
    /// A long pause is padded to its midpoint, but only up to a bound.
    ///
    /// The midpoint rule is the reference's and stays: a pause really does have
    /// a middle, and that is where the boundary belongs when the pause is the
    /// gap between two words. What it cannot survive is a pause that is not a
    /// gap between two words -- the long silence after a line ends and before
    /// the next one starts. There the midpoint is deep inside dead air, and the
    /// token in front of it inherits seconds of it.
    ///
    /// An earlier version of this test forbade any cap, on the grounds that one
    /// had been tried and measured worse: it pulled start boundaries late and
    /// end boundaries early, because it shrank the word from both sides. Both
    /// halves of that objection are specific to a cap expressed as a multiple
    /// of the mean token duration, and that is the version that fails:
    /// measured over 15,722 aligned characters it fired on 7.9% of tokens and
    /// cut more real speech than it released, because in read speech the long
    /// spans it caught were held vowels.
    ///
    /// The bound here is in seconds and one-sided. It never touches a start, and
    /// it never touches the token's own frames -- only how much of the following
    /// pause it may claim. Read speech, measured, has a token tail that reaches
    /// past the last detected speech by a median and a 99th percentile of 0.00 s,
    /// with 0.1% of tokens past half a second, so the bound is inert there.
    #[test]
    fn a_long_pause_pads_to_its_midpoint_but_no_further() {
        let gap = 30i64; // 600 ms of silence at 50 Hz
        // blank 0..=1, token A at 2, blank 3..=3+gap, token B after it
        let mut states: Vec<i32> = vec![0, 0, 1];
        states.extend(std::iter::repeat(0).take(gap as usize));
        states.push(3);
        let frame_scores: Vec<f64> = vec![-1.0; states.len()];
        let token_ids = vec![7usize, 9usize];
        let pieces = vec!["a".to_string(), "b".to_string()];

        let (toks, _) = collapse(&states, &frame_scores, &token_ids, Some(&pieces), 50.0);

        let run_start = 3i64;
        let run_end = run_start + gap - 1;
        let expected = (run_start + run_end) / 2;
        let b_own_start = 3 + gap;
        // B's start still lands in the silence, at the midpoint: the cap is on
        // the END of a token and never moves a start.
        assert!(
            toks[1].start_frame < b_own_start,
            "a pause must still move the boundary into the silence"
        );
        assert!(
            b_own_start - toks[1].start_frame <= b_own_start - expected + 1,
            "the start must not be pulled later than the midpoint"
        );
        // A's end would be the same midpoint -- 15 frames past its own last
        // frame -- and the bound is 1.0 s, so here it stands.
        assert_eq!(toks[0].end_frame, expected, "a short pause pads to its midpoint");
    }

    /// The same pause, long enough that the midpoint is far past the speech.
    #[test]
    fn a_pause_longer_than_the_bound_does_not_own_the_token() {
        let gap = 1000i64; // 20 s of silence
        let mut states: Vec<i32> = vec![0, 0, 1];
        states.extend(std::iter::repeat(0).take(gap as usize));
        states.push(3);
        let frame_scores: Vec<f64> = vec![-1.0; states.len()];
        let token_ids = vec![7usize, 9usize];
        let pieces = vec!["a".to_string(), "b".to_string()];

        let (toks, _) = collapse(&states, &frame_scores, &token_ids, Some(&pieces), 50.0);

        // A occupied frame 2 and would have been padded to frame 502 -- halfway
        // through 20 seconds of nothing. The bound is 1.0 s = 50 frames.
        let max_pad = 50i64;
        assert_eq!(toks[0].end_frame, 2 + max_pad, "A may claim at most 1 s of the pause");
        assert!(
            toks[1].start_frame < 3 + gap,
            "B's start still comes from the pause, not from its own onset"
        );
    }

    fn sample_row() -> (Vec<f64>, Vec<f32>, Vec<u64>) {
        let s = 17;
        let mut prev = vec![0.0; s];
        let mut emit = vec![0.0f32; s];
        let mut skip_dead = vec![0u64; s];
        for i in 0..s {
            prev[i] = (i as f64) * 0.37 - 2.5;
            emit[i] = -0.05 * (i as f32);
        }
        // Ties and dead skips, including -inf lanes.
        prev[4] = prev[3];
        prev[5] = f64::NEG_INFINITY;
        prev[8] = prev[6];
        prev[10] = prev[9];
        prev[11] = prev[9];
        skip_dead[3] = u64::MAX;
        skip_dead[6] = u64::MAX;
        skip_dead[7] = u64::MAX;
        skip_dead[12] = u64::MAX;
        (prev, emit, skip_dead)
    }

    /// The linear-space traceback replays each segment from its checkpoint
    /// instead of keeping every backpointer, so the segment length must not
    /// change the answer — only the memory it takes to get there.
    #[test]
    fn linear_space_matches_single_pass() {
        let (t, v, l) = (97usize, 24usize, 9usize);
        let blank = 0usize;
        let token_ids: Vec<usize> = (1..=l).map(|i| (i * 5) % v).collect();
        let pieces: Vec<String> = token_ids.iter().map(|i| i.to_string()).collect();
        let log_probs: Vec<f32> = (0..t * v)
            .map(|i| -((i % 53) as f32) * 0.13 - ((i / v) as f32 % 5.0) * 0.09)
            .collect();
        let labels = build_expanded_labels(&token_ids, blank);
        let s = labels.len();
        let mut gathered = Vec::with_capacity(t * s);
        for f in 0..t {
            for &st in &labels {
                gathered.push(log_probs[f * v + st]);
            }
        }

        let want = align_with(
            &GatheredRows { gathered: &gathered, num_states: s },
            t,
            &labels,
            blank,
            usize::MAX,
            &token_ids,
            50.0,
            Some(&pieces),
            true,
            Some(t), // single pass
            Some(true),
            None,
            None,
            0,
        )
        .unwrap();
        for seg in [1usize, 2, 3, 7, 16, 31, 48, 64, 96, 97] {
            let got = align_with(
                &GatheredRows { gathered: &gathered, num_states: s },
                t,
                &labels,
                blank,
                usize::MAX,
                &token_ids,
                50.0,
                Some(&pieces),
                true,
                Some(seg),
                Some(true),
                None,
                None,
                0,
            )
            .unwrap();
            assert_eq!(
                got.frame_path, want.frame_path,
                "segment {seg}: path differs"
            );
            assert_eq!(got.log_prob.to_bits(), want.log_prob.to_bits(), "segment {seg}: log_prob");
            for (a, b) in got.frame_scores.iter().zip(&want.frame_scores) {
                assert_eq!(a.to_bits(), b.to_bits(), "segment {seg}: frame score");
            }
        }
    }

    /// The banded DP must land on the same alignment as the full-width row,
    /// bit for bit, whatever the segment length.  The shapes ride the band
    /// edges: `T == L` forces every transition to be a skip (the band is one
    /// state wide and the last blank is unreachable, so the argmax over the
    /// terminal pair sees a -inf), `T == L+1` / `L+2` add slack, the
    /// repeated-token shape kills skip arcs, and the wide shape crosses the
    /// parallel-split threshold with the lower band active.  (An infeasible
    /// transcript — audio that cannot hold it through legal arcs — is
    /// deliberately absent: the full run then walks the path through states
    /// no banded row computed, and the two garbles are not comparable.)
    #[test]
    fn banded_matches_full_width() {
        let v = 40961usize; // prime past every token index: no token is the blank
        let blank = 0usize;
        let step = |l: usize| (1..=l).map(|i| (i * 7) % v).collect::<Vec<usize>>();
        let shapes: Vec<(usize, Vec<usize>)> = vec![
            (97, step(9)),
            (9, step(9)),
            (10, step(9)),
            (11, step(9)),
            (200, step(7)),
            (97, vec![5, 5, 10, 5, 15, 15, 20, 1, 6]),
            // S = 16601, T - L = 8200: the band crosses PAR_ROW_MIN_STATES
            // while the lower bound is live (it opens at state 1 mid-byte)
            (16500, step(8300)),
        ];
        for (ti, (t_len, token_ids)) in shapes.into_iter().enumerate() {
            let l = token_ids.len();
            let labels = build_expanded_labels(&token_ids, blank);
            let s = labels.len();
            // Generate only the gathered columns. The wide shape would otherwise
            // hold another 2.52 GiB of dense scores that only shape zero reads.
            let score = |i: usize| -((i % 89) as f32) * 0.11 - ((i / v) as f32 % 7.0) * 0.05;
            let mut gathered = Vec::with_capacity(t_len * s);
            for f in 0..t_len {
                for &st in &labels {
                    gathered.push(score(f * v + st));
                }
            }
            let pieces: Vec<String> = token_ids.iter().map(|i| i.to_string()).collect();

            for seg in [t_len, 7] {
                let em = GatheredRows { gathered: &gathered, num_states: s };
                let full = align_with(
                    &em, t_len, &labels, blank, usize::MAX, &token_ids, 50.0, Some(&pieces), true,
                    Some(seg), Some(false), None, None, 0,
                )
                .unwrap();
                let banded = align_with(
                    &em, t_len, &labels, blank, usize::MAX, &token_ids, 50.0, Some(&pieces), true,
                    Some(seg), Some(true), None, None, 0,
                )
                .unwrap();
                assert_eq!(
                    banded.frame_path, full.frame_path,
                    "shape {ti} (T={t_len}, L={l}) seg {seg}: path differs"
                );
                assert_eq!(
                    banded.log_prob.to_bits(),
                    full.log_prob.to_bits(),
                    "shape {ti} seg {seg}: log_prob"
                );
                for (a, b) in banded.frame_scores.iter().zip(&full.frame_scores) {
                    assert_eq!(a.to_bits(), b.to_bits(), "shape {ti} seg {seg}: frame score");
                }
            }

            // the first shape also through the (T, V) emissions, whose banded
            // fill blanks the band and re-pins the token columns inside it
            if ti == 0 {
                let log_probs: Vec<f32> = (0..t_len * v).map(score).collect();
                let em = FullRows {
                    log_probs: &log_probs,
                    vocab: v,
                    labels: &labels,
                    blank_id: blank,
                };
                let full = align_with(
                    &em, t_len, &labels, blank, usize::MAX, &token_ids, 50.0, Some(&pieces), true,
                    Some(t_len), Some(false), None, None, 0,
                )
                .unwrap();
                let banded = align_with(
                    &em, t_len, &labels, blank, usize::MAX, &token_ids, 50.0, Some(&pieces), true,
                    Some(t_len), Some(true), None, None, 0,
                )
                .unwrap();
                assert_eq!(banded.frame_path, full.frame_path, "full rows: path");
                assert_eq!(banded.log_prob.to_bits(), full.log_prob.to_bits());
            }
        }
    }

    /// The team must be a pure re-partitioning: same kernel, same per-state
    /// order, bit-identical alphas and backpointers.
    #[test]
    fn team_rows_match_serial_rows() {
        let (t_len, v, l) = (2000usize, 64usize, 200usize);
        let blank = 0usize;
        let token_ids: Vec<usize> = (1..=l).map(|i| (i * 7) % v).collect();
        let log_probs: Vec<f32> = (0..t_len * v)
            .map(|i| -((i % 89) as f32) * 0.11 - ((i / v) as f32 % 7.0) * 0.05)
            .collect();
        let labels = build_expanded_labels(&token_ids, blank);
        let s = labels.len();
        let rb = row_bytes(s);

        let run = |force_team: bool| {
            let em = FullRows { log_probs: &log_probs, vocab: v, labels: &labels, blank_id: blank };
            let mut dp = Dp::new(&em, s, rb, &labels, blank, usize::MAX, &token_ids, t_len, true);
            if force_team {
                dp.team = RowTeam::maybe_spawn(s, t_len, true);
                assert!(dp.team.is_some(), "the test expects a team to spawn");
            }
            let nback = (t_len - 1) * rb;
            let mut back = vec![0u8; nback];
            dp.run(1, t_len, Some(&mut back));
            (dp.prev, back)
        };
        let (want_prev, want_back) = run(false);
        let (got_prev, got_back) = run(true);
        assert_eq!(got_prev.len(), want_prev.len());
        for (i, (a, b)) in got_prev.iter().zip(&want_prev).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "alpha {i}");
        }
        assert_eq!(got_back, want_back, "backpointers");
    }

    #[test]
    fn scalar_tie_break_is_stay_then_advance() {
        let emit = [0.0, 0.0, 0.0];
        let skip_dead = [u64::MAX, u64::MAX, 0];
        let star4 = [0u8; 1]; // no star states: the emission reads as gathered
        let mut next = [0.0f64; 3];
        let mut back = [0xffu8; 1]; // one packed byte covers 3 states
        let choice = |b: &[u8]| get_back(b, 2);
        // st=2: stay=prev[2], advance=prev[1], skip=prev[0]
        // stay == advance > skip -> stay
        let prev = [0.0, 1.0, 1.0];
        dp_range_scalar(&prev, &emit, &skip_dead, &star4, &mut next, Some(&mut back), 0);
        assert_eq!(choice(&back), 0, "equal stay and advance keeps stay");

        // stay < advance == skip -> advance
        let prev = [5.0, 5.0, 0.0];
        dp_range_scalar(&prev, &emit, &skip_dead, &star4, &mut next, Some(&mut back), 0);
        assert_eq!(choice(&back), 1, "equal advance and skip keeps advance");

        // stay < advance < skip -> skip
        let prev = [9.0, 4.0, 0.0];
        dp_range_scalar(&prev, &emit, &skip_dead, &star4, &mut next, Some(&mut back), 0);
        assert_eq!(choice(&back), 2);

        // dead skip cannot win even if prev[st-2] is larger
        let prev = [9.0, 1.0, 0.0];
        let skip_dead = [u64::MAX, u64::MAX, u64::MAX];
        dp_range_scalar(&prev, &emit, &skip_dead, &star4, &mut next, Some(&mut back), 0);
        assert_eq!(choice(&back), 1);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_row_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let (prev, emit, skip_dead) = sample_row();
        let s = prev.len();
        let star4 = vec![0u8; s.div_ceil(4)];
        let mut n1 = vec![0.0f64; s];
        let mut b1 = vec![9u8; row_bytes(s)];
        let mut n2 = vec![0.0f64; s];
        let mut b2 = vec![9u8; row_bytes(s)];
        // through the real driver, so the parallel split is covered too: 17
        // states over 20 threads means four chunks
        dp_row_par(&prev, &emit, &skip_dead, &star4, &mut n1, Some(&mut b1), false);
        dp_row_par(&prev, &emit, &skip_dead, &star4, &mut n2, Some(&mut b2), true);
        // the vector loop writes whole bytes, so compare the decoded choices
        for i in 0..s {
            assert_eq!(
                get_back(&b1, i),
                get_back(&b2, i),
                "backpointer {i}: {:#04x} vs {:#04x}",
                get_back(&b1, i),
                get_back(&b2, i)
            );
        }
        for i in 0..s {
            assert!(
                n1[i] == n2[i] || (n1[i].is_nan() && n2[i].is_nan()),
                "score {i}: {} vs {}",
                n1[i],
                n2[i]
            );
        }
    }

    /// The gathered matrix path must produce bit-identical alignments to
    /// the full (T, V) path — the GPU gather kernel relies on this.
    #[test]
    fn gathered_matches_full_matrix() {
        let (t, v, l) = (97usize, 40usize, 11usize);
        let blank = 0usize;
        let token_ids: Vec<usize> = (1..=l).map(|i| (i * 3) % v).collect();
        let pieces: Vec<String> = token_ids.iter().map(|i| i.to_string()).collect();
        let log_probs: Vec<f32> = (0..t * v)
            .map(|i| -((i % 89) as f32) * 0.11 - ((i / v) as f32 % 7.0) * 0.05)
            .collect();

        let want = ctc_forced_align(
            &log_probs, t, v, &token_ids, blank, 50.0, Some(&pieces), false,
        )
        .unwrap();

        let labels = build_expanded_labels(&token_ids, blank);
        let s = labels.len();
        let mut gathered = Vec::with_capacity(t * s);
        for f in 0..t {
            for &st in &labels {
                gathered.push(log_probs[f * v + st]);
            }
        }
        let got = ctc_forced_align_gathered(
            &gathered, t, s, &token_ids, 50.0, Some(&pieces),
        )
        .unwrap();

        assert_eq!(got.tokens.len(), want.tokens.len());
        for (g, w) in got.tokens.iter().zip(&want.tokens) {
            assert_eq!((g.start_frame, g.end_frame), (w.start_frame, w.end_frame));
            assert_eq!(g.score.to_bits(), w.score.to_bits(), "token score bits");
        }
        assert_eq!(got.log_prob.to_bits(), want.log_prob.to_bits());
        for (a, b) in got.frame_scores.iter().zip(&want.frame_scores) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// The per-window trellis the aligner actually feeds the DP must land on
    /// the same alignment as the contiguous one, for a block size that does
    /// not divide the frame count (so the last block is short).
    #[test]
    fn chunked_gathered_matches_contiguous() {
        let (t, v, l, per) = (97usize, 40usize, 11usize, 13usize);
        let blank = 0usize;
        let token_ids: Vec<usize> = (1..=l).map(|i| (i * 3) % v).collect();
        let pieces: Vec<String> = token_ids.iter().map(|i| i.to_string()).collect();
        let log_probs: Vec<f32> = (0..t * v)
            .map(|i| -((i % 89) as f32) * 0.11 - ((i / v) as f32 % 7.0) * 0.05)
            .collect();
        let want = ctc_forced_align(
            &log_probs, t, v, &token_ids, blank, 50.0, Some(&pieces), false,
        )
        .unwrap();

        let labels = build_expanded_labels(&token_ids, blank);
        let s = labels.len();
        let mut flat = Vec::with_capacity(t * s);
        for f in 0..t {
            for &st in &labels {
                flat.push(log_probs[f * v + st]);
            }
        }
        let blocks = flat
            .chunks(per * s)
            .map(|c| c.to_vec())
            .collect::<Vec<_>>();
        let trellis = GatheredChunks {
            chunks: blocks,
            frames_per_chunk: per.min(t),
            num_states: s,
        };
        trellis.validate().unwrap();
        assert_eq!(trellis.total_frames(), t);

        let got = ctc_forced_align_gathered_chunks(&trellis, &token_ids, 50.0, Some(&pieces))
            .unwrap();

        assert_eq!(got.tokens.len(), want.tokens.len());
        for (g, w) in got.tokens.iter().zip(&want.tokens) {
            assert_eq!((g.start_frame, g.end_frame), (w.start_frame, w.end_frame));
            assert_eq!(g.score.to_bits(), w.score.to_bits(), "token score bits");
        }
        assert_eq!(got.log_prob.to_bits(), want.log_prob.to_bits());
        for (a, b) in got.frame_scores.iter().zip(&want.frame_scores) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// A short block before the last one would shift every later frame and
    /// return a plausible but wrong alignment, so it has to be an error.
    #[test]
    fn chunked_gathered_rejects_short_middle_block() {
        let (t, v, l) = (40usize, 20usize, 5usize);
        let blank = 0usize;
        let token_ids: Vec<usize> = (1..=l).map(|i| (i * 3) % v).collect();
        let pieces: Vec<String> = token_ids.iter().map(|i| i.to_string()).collect();
        let log_probs: Vec<f32> = (0..t * v).map(|i| -((i % 89) as f32) * 0.11).collect();
        let labels = build_expanded_labels(&token_ids, blank);
        let s = labels.len();
        let per = 10usize;
        let mut flat = Vec::new();
        for f in 0..t {
            for &st in &labels {
                flat.push(log_probs[f * v + st]);
            }
        }
        let mut blocks: Vec<Vec<f32>> = flat.chunks(per * s).map(|c| c.to_vec()).collect();
        blocks[0].truncate(per * s - s); // one row short, not the last block

        let trellis = GatheredChunks { chunks: blocks, frames_per_chunk: per, num_states: s };
        let err = trellis.validate().unwrap_err();
        assert!(err.to_string().contains("block 0"), "{err}");
        assert!(
            ctc_forced_align_gathered_chunks(&trellis, &token_ids, 50.0, Some(&pieces)).is_err()
        );
    }
}
