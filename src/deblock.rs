// Copyright (c) 2018-2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::api::FrameType;
use crate::color::ChromaSampling::Cs400;
use crate::context::*;
use crate::cpu_features::CpuFeatureLevel;
use crate::encoder::FrameInvariants;
use crate::partition::RefType::*;
use crate::predict::PredictionMode::*;
use crate::quantize::*;
use crate::tiling::*;
use crate::util::{clamp, ILog, Pixel};
use crate::DeblockState;
use rayon::iter::*;
use std::cmp;

cfg_if::cfg_if! {
  if #[cfg(nasm_x86_64)] {
    use crate::asm::x86::deblock::*;
  } else {
    use self::rust::*;
  }
}

fn deblock_adjusted_level(
  deblock: &DeblockState, block: &Block, pli: usize, vertical: bool,
) -> usize {
  let idx = if pli == 0 { usize::from(!vertical) } else { pli + 1 };

  let level = if deblock.block_deltas_enabled {
    // By-block filter strength delta, if the feature is active.
    let block_delta = if deblock.block_delta_multi {
      block.deblock_deltas[idx] << deblock.block_delta_shift
    } else {
      block.deblock_deltas[0] << deblock.block_delta_shift
    };

    // Add to frame-specified filter strength (Y-vertical, Y-horizontal, U, V)
    clamp(block_delta + deblock.levels[idx] as i8, 0, MAX_LOOP_FILTER as i8)
      as u8
  } else {
    deblock.levels[idx]
  };

  // if fi.seg_feaure_active {
  // rav1e does not yet support segments or segment features
  // }

  // Are delta modifiers for specific references and modes active?  If so, add them too.
  if deblock.deltas_enabled {
    let mode = block.mode;
    let reference = block.ref_frames[0];
    let mode_type = usize::from(
      mode >= NEARESTMV && mode != GLOBALMV && mode != GLOBAL_GLOBALMV,
    );
    let l5 = level >> 5;
    clamp(
      level as i32
        + ((deblock.ref_deltas[reference.to_index()] as i32) << l5)
        + if reference == INTRA_FRAME {
          0
        } else {
          (deblock.mode_deltas[mode_type] as i32) << l5
        },
      0,
      MAX_LOOP_FILTER as i32,
    ) as usize
  } else {
    level as usize
  }
}

#[inline]
fn deblock_left<'a, T: Pixel>(
  blocks: &'a TileBlocks, in_bo: TileBlockOffset, p: &PlaneRegion<T>,
) -> &'a Block {
  let xdec = p.plane_cfg.xdec;
  let ydec = p.plane_cfg.ydec;

  // subsampled chroma uses odd mi row/col
  // We already know we're not at the upper/left corner, so prev_block is in frame
  &blocks[in_bo.0.y | ydec][(in_bo.0.x | xdec) - (1 << xdec)]
}

#[inline]
fn deblock_up<'a, T: Pixel>(
  blocks: &'a TileBlocks, in_bo: TileBlockOffset, p: &PlaneRegion<T>,
) -> &'a Block {
  let xdec = p.plane_cfg.xdec;
  let ydec = p.plane_cfg.ydec;

  // subsampled chroma uses odd mi row/col
  &blocks[(in_bo.0.y | ydec) - (1 << ydec)][in_bo.0.x | xdec]
}

// Must be called on a tx edge, and not on a frame edge.  This is enforced above the call.
fn deblock_size<T: Pixel>(
  block: &Block, prev_block: &Block, p: &PlaneRegion<T>, pli: usize,
  vertical: bool, block_edge: bool,
) -> usize {
  let xdec = p.plane_cfg.xdec;
  let ydec = p.plane_cfg.ydec;

  // filter application is conditional on skip and block edge
  if !(block_edge
    || !block.skip
    || !prev_block.skip
    || block.ref_frames[0] == INTRA_FRAME
    || prev_block.ref_frames[0] == INTRA_FRAME)
  {
    0
  } else {
    let (txsize, prev_txsize) = if pli == 0 {
      (block.txsize, prev_block.txsize)
    } else {
      (
        block.bsize.largest_chroma_tx_size(xdec, ydec),
        prev_block.bsize.largest_chroma_tx_size(xdec, ydec),
      )
    };
    let (tx_n, prev_tx_n) = if vertical {
      (cmp::max(txsize.width_mi(), 1), cmp::max(prev_txsize.width_mi(), 1))
    } else {
      (cmp::max(txsize.height_mi(), 1), cmp::max(prev_txsize.height_mi(), 1))
    };
    cmp::min(
      if pli == 0 { 14 } else { 6 },
      cmp::min(tx_n, prev_tx_n) << MI_SIZE_LOG2,
    )
  }
}

// Must be called on a tx edge
#[inline]
fn deblock_level(
  deblock: &DeblockState, block: &Block, prev_block: &Block, pli: usize,
  vertical: bool,
) -> usize {
  let level = deblock_adjusted_level(deblock, block, pli, vertical);
  if level == 0 {
    deblock_adjusted_level(deblock, prev_block, pli, vertical)
  } else {
    level
  }
}

pub(crate) mod rust {
  use crate::context::MAX_LOOP_FILTER;
  use crate::cpu_features::CpuFeatureLevel;
  use crate::tiling::{PlaneRegion, PlaneRegionMut};
  use crate::util::{clamp, Pixel};
  use std::cmp;

  // four taps, 4 outputs (two are trivial)
  #[inline]
  fn filter_narrow2_4(
    p1: i32, p0: i32, q0: i32, q1: i32, shift: usize,
  ) -> [i32; 4] {
    let filter0 = clamp(p1 - q1, -128 << shift, (128 << shift) - 1);
    let filter1 =
      clamp(filter0 + 3 * (q0 - p0) + 4, -128 << shift, (128 << shift) - 1)
        >> 3;
    // be certain our optimization removing a clamp is sound
    debug_assert!({
      let base =
        clamp(filter0 + 3 * (q0 - p0), -128 << shift, (128 << shift) - 1);
      let test = clamp(base + 4, -128 << shift, (128 << shift) - 1) >> 3;
      filter1 == test
    });
    let filter2 =
      clamp(filter0 + 3 * (q0 - p0) + 3, -128 << shift, (128 << shift) - 1)
        >> 3;
    // be certain our optimization removing a clamp is sound
    debug_assert!({
      let base =
        clamp(filter0 + 3 * (q0 - p0), -128 << shift, (128 << shift) - 1);
      let test = clamp(base + 3, -128 << shift, (128 << shift) - 1) >> 3;
      filter2 == test
    });
    [
      p1,
      clamp(p0 + filter2, 0, (256 << shift) - 1),
      clamp(q0 - filter1, 0, (256 << shift) - 1),
      q1,
    ]
  }

  // four taps, 4 outputs
  #[inline]
  fn filter_narrow4_4(
    p1: i32, p0: i32, q0: i32, q1: i32, shift: usize,
  ) -> [i32; 4] {
    let filter1 =
      clamp(3 * (q0 - p0) + 4, -128 << shift, (128 << shift) - 1) >> 3;
    // be certain our optimization removing a clamp is sound
    debug_assert!({
      let base = clamp(3 * (q0 - p0), -128 << shift, (128 << shift) - 1);
      let test = clamp(base + 4, -128 << shift, (128 << shift) - 1) >> 3;
      filter1 == test
    });
    let filter2 =
      clamp(3 * (q0 - p0) + 3, -128 << shift, (128 << shift) - 1) >> 3;
    // be certain our optimization removing a clamp is sound
    debug_assert!({
      let base = clamp(3 * (q0 - p0), -128 << shift, (128 << shift) - 1);
      let test = clamp(base + 3, -128 << shift, (128 << shift) - 1) >> 3;
      filter2 == test
    });
    let filter3 = (filter1 + 1) >> 1;
    [
      clamp(p1 + filter3, 0, (256 << shift) - 1),
      clamp(p0 + filter2, 0, (256 << shift) - 1),
      clamp(q0 - filter1, 0, (256 << shift) - 1),
      clamp(q1 - filter3, 0, (256 << shift) - 1),
    ]
  }

  // six taps, 4 outputs (telescoping recurrence, identical to direct sums)
  #[inline]
  const fn filter_wide6_4(
    p2: i32, p1: i32, p0: i32, q0: i32, q1: i32, q2: i32,
  ) -> [i32; 4] {
    let s0 = p2 * 3 + p1 * 2 + p0 * 2 + q0 + 4;
    let s1 = s0 - p2 * 2 + q0 + q1;
    let s2 = s1 - p2 - p1 + q1 + q2;
    let s3 = s2 - p1 - p0 + q2 * 2;
    [s0 >> 3, s1 >> 3, s2 >> 3, s3 >> 3]
  }

  // eight taps, 6 outputs (telescoping recurrence, identical to direct sums)
  #[inline]
  const fn filter_wide8_6(
    p3: i32, p2: i32, p1: i32, p0: i32, q0: i32, q1: i32, q2: i32, q3: i32,
  ) -> [i32; 6] {
    let s0 = p3 * 3 + p2 * 2 + p1 + p0 + q0 + 4;
    let s1 = s0 - p3 - p2 + p1 + q1;
    let s2 = s1 - p3 - p1 + p0 + q2;
    let s3 = s2 - p3 - p0 + q0 + q3;
    let s4 = s3 - p2 - q0 + q1 + q3;
    let s5 = s4 - p1 - q1 + q2 + q3;
    [s0 >> 3, s1 >> 3, s2 >> 3, s3 >> 3, s4 >> 3, s5 >> 3]
  }

  // fourteen taps, 12 outputs (telescoping recurrence, identical to direct sums)
  #[inline]
  const fn filter_wide14_12(
    p6: i32, p5: i32, p4: i32, p3: i32, p2: i32, p1: i32, p0: i32, q0: i32,
    q1: i32, q2: i32, q3: i32, q4: i32, q5: i32, q6: i32,
  ) -> [i32; 12] {
    let s0 = p6 * 7 + p5 * 2 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + 8;
    let s1 = s0 - p6 * 2 + p3 + q1;
    let s2 = s1 - p6 - p5 + p2 + q2;
    let s3 = s2 - p6 - p4 + p1 + q3;
    let s4 = s3 - p6 - p3 + p0 + q4;
    let s5 = s4 - p6 - p2 + q0 + q5;
    let s6 = s5 - p6 - p1 + q1 + q6;
    let s7 = s6 - p5 - p0 + q2 + q6;
    let s8 = s7 - p4 - q0 + q3 + q6;
    let s9 = s8 - p3 - q1 + q4 + q6;
    let s10 = s9 - p2 - q2 + q5 + q6;
    let s11 = s10 - p1 - q3 + q6 * 2;
    [
      s0 >> 4,
      s1 >> 4,
      s2 >> 4,
      s3 >> 4,
      s4 >> 4,
      s5 >> 4,
      s6 >> 4,
      s7 >> 4,
      s8 >> 4,
      s9 >> 4,
      s10 >> 4,
      s11 >> 4,
    ]
  }

  #[inline]
  fn copy_horizontal<T: Pixel>(
    dst: &mut PlaneRegionMut<'_, T>, x: usize, y: usize, src: &[i32],
  ) {
    let row = &mut dst[y][x..];
    for (dst, src) in row.iter_mut().take(src.len()).zip(src) {
      *dst = T::cast_from(*src);
    }
  }

  #[inline]
  fn copy_vertical<T: Pixel>(
    dst: &mut PlaneRegionMut<'_, T>, x: usize, y: usize, src: &[i32],
  ) {
    for (i, v) in src.iter().enumerate() {
      let p = &mut dst[y + i][x];
      *p = T::cast_from(*v);
    }
  }

  #[inline]
  const fn sq_diff(a: i32, b: i32) -> i64 {
    let d = a - b;
    (d * d) as i64
  }

  #[inline]
  const fn limit_to_level(limit: i32, shift: usize) -> i32 {
    (limit + (1 << shift) - 1) >> shift
  }

  // Exact division by 3 for q = (blimit + (1 << shift) - 1) >> shift <= 767
  // (maximum possible q across 8/10/12-bit pixels is 640).
  #[inline]
  const fn blimit_to_level(blimit: i32, shift: usize) -> i32 {
    let q = (blimit + (1 << shift) - 1) >> shift;
    let x = if q >= 2 { q - 2 } else { 0 };
    (x * 21846) >> 16
  }

  #[inline]
  const fn thresh_to_level(thresh: i32, shift: usize) -> i32 {
    (thresh + (1 << shift) - 1) >> shift << 4
  }

  #[inline]
  fn sse_narrow_deltas(
    p1: i32, p0: i32, q0: i32, q1: i32, a_p1: i32, a_p0: i32, a_q0: i32,
    a_q1: i32, sq_p1: i64, sq_p0: i64, sq_q0: i64, sq_q1: i64, mask: usize,
    nhev: usize, shift: usize,
  ) -> (i64, i64) {
    let d1 = if nhev != mask {
      let n2 = filter_narrow2_4(p1, p0, q0, q1, shift);
      (sq_diff(a_p0, n2[1]) + sq_diff(a_q0, n2[2])) - (sq_p0 + sq_q0)
    } else {
      0
    };
    let d2 = if nhev <= MAX_LOOP_FILTER {
      let n4 = filter_narrow4_4(p1, p0, q0, q1, shift);
      (sq_diff(a_p1, n4[0])
        + sq_diff(a_p0, n4[1])
        + sq_diff(a_q0, n4[2])
        + sq_diff(a_q1, n4[3]))
        - (sq_p1 + sq_p0 + sq_q0 + sq_q1)
        - d1
    } else {
      -d1
    };
    (d1, d2)
  }

  #[inline]
  fn deblock_size4_inner(
    [p1, p0, q0, q1]: [i32; 4], level: usize, bd: usize,
  ) -> Option<[i32; 4]> {
    let shift = bd - 8;
    let limit = (level as i32) << shift;
    let blimit = (3 * level as i32 + 4) << shift;
    let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
    let bl = (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1);
    if inner <= limit && bl <= blimit {
      let thresh = (level as i32 >> 4) << shift;
      let x = if inner <= thresh {
        filter_narrow4_4(p1, p0, q0, q1, shift)
      } else {
        filter_narrow2_4(p1, p0, q0, q1, shift)
      };
      Some(x)
    } else {
      None
    }
  }

  // Assumes rec[0] is set 2 taps back from the edge
  #[inline]
  pub fn deblock_v_size4<T: Pixel>(
    rec: &mut PlaneRegionMut<'_, T>, level: usize, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    for y in 0..4 {
      let p = &rec[y];
      let vals = [p[0].as_(), p[1].as_(), p[2].as_(), p[3].as_()];
      if let Some(data) = deblock_size4_inner(vals, level, bd) {
        copy_horizontal(rec, 0, y, &data);
      }
    }
  }

  // Assumes rec[0] is set 2 taps back from the edge
  #[inline]
  pub fn deblock_h_size4<T: Pixel>(
    rec: &mut PlaneRegionMut<'_, T>, level: usize, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    for x in 0..4 {
      let vals =
        [rec[0][x].as_(), rec[1][x].as_(), rec[2][x].as_(), rec[3][x].as_()];
      if let Some(data) = deblock_size4_inner(vals, level, bd) {
        copy_vertical(rec, x, 0, &data);
      }
    }
  }

  // Assumes rec[0] and src[0] are set 2 taps back from the edge.
  // Accesses four taps, accumulates four pixels into the tally
  #[inline]
  pub fn sse_size4<T: Pixel>(
    rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>,
    tally: &mut [i64; MAX_LOOP_FILTER + 2], horizontal_p: bool, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    let shift = bd - 8;
    for i in 0..4 {
      let (p1, p0, q0, q1, a) = if horizontal_p {
        (
          rec[0][i].as_(),
          rec[1][i].as_(),
          rec[2][i].as_(),
          rec[3][i].as_(),
          [src[0][i].as_(), src[1][i].as_(), src[2][i].as_(), src[3][i].as_()],
        )
      } else {
        (
          rec[i][0].as_(),
          rec[i][1].as_(),
          rec[i][2].as_(),
          rec[i][3].as_(),
          [src[i][0].as_(), src[i][1].as_(), src[i][2].as_(), src[i][3].as_()],
        )
      };

      let sq0 = sq_diff(a[0], p1);
      let sq1 = sq_diff(a[1], p0);
      let sq2 = sq_diff(a[2], q0);
      let sq3 = sq_diff(a[3], q1);
      let sse_none = sq0 + sq1 + sq2 + sq3;
      tally[0] += sse_none;

      let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
      let bl = (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1);
      let mask = clamp(
        cmp::max(limit_to_level(inner, shift), blimit_to_level(bl, shift))
          as usize,
        1,
        MAX_LOOP_FILTER + 1,
      );
      if mask == MAX_LOOP_FILTER + 1 {
        continue;
      }
      let nhev = clamp(
        thresh_to_level(inner, shift) as usize,
        mask,
        MAX_LOOP_FILTER + 1,
      );
      let (d1, d2) = sse_narrow_deltas(
        p1, p0, q0, q1, a[0], a[1], a[2], a[3], sq0, sq1, sq2, sq3, mask,
        nhev, shift,
      );
      tally[mask] += d1;
      tally[nhev] += d2;
    }
  }

  #[inline]
  fn flat6(p2: i32, p1: i32, p0: i32, q0: i32, q1: i32, q2: i32) -> i32 {
    cmp::max(
      (p1 - p0).abs(),
      cmp::max((q1 - q0).abs(), cmp::max((p2 - p0).abs(), (q2 - q0).abs())),
    )
  }

  #[inline]
  fn deblock_size6_inner(
    [p2, p1, p0, q0, q1, q2]: [i32; 6], level: usize, bd: usize,
  ) -> Option<[i32; 4]> {
    let shift = bd - 8;
    let limit = (level as i32) << shift;
    let blimit = (3 * level as i32 + 4) << shift;
    let d10 = (p1 - p0).abs();
    let dq10 = (q1 - q0).abs();
    let inner = cmp::max(d10, dq10);
    let adj = cmp::max(inner, cmp::max((p2 - p1).abs(), (q2 - q1).abs()));
    let bl = (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1);
    if adj <= limit && bl <= blimit {
      let flat = 1i32 << shift;
      let thresh = (level as i32 >> 4) << shift;
      let x = if cmp::max(inner, cmp::max((p2 - p0).abs(), (q2 - q0).abs()))
        <= flat
      {
        filter_wide6_4(p2, p1, p0, q0, q1, q2)
      } else if inner <= thresh {
        filter_narrow4_4(p1, p0, q0, q1, shift)
      } else {
        filter_narrow2_4(p1, p0, q0, q1, shift)
      };
      Some(x)
    } else {
      None
    }
  }

  // Assumes slice[0] is set 3 taps back from the edge
  pub fn deblock_v_size6<T: Pixel>(
    rec: &mut PlaneRegionMut<'_, T>, level: usize, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    for y in 0..4 {
      let p = &rec[y];
      let vals = [
        p[0].as_(),
        p[1].as_(),
        p[2].as_(),
        p[3].as_(),
        p[4].as_(),
        p[5].as_(),
      ];
      if let Some(data) = deblock_size6_inner(vals, level, bd) {
        copy_horizontal(rec, 1, y, &data);
      }
    }
  }

  // Assumes slice[0] is set 3 taps back from the edge
  pub fn deblock_h_size6<T: Pixel>(
    rec: &mut PlaneRegionMut<'_, T>, level: usize, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    for x in 0..4 {
      let vals = [
        rec[0][x].as_(),
        rec[1][x].as_(),
        rec[2][x].as_(),
        rec[3][x].as_(),
        rec[4][x].as_(),
        rec[5][x].as_(),
      ];
      if let Some(data) = deblock_size6_inner(vals, level, bd) {
        copy_vertical(rec, x, 1, &data);
      }
    }
  }

  // Assumes rec[0] and src[0] are set 3 taps back from the edge.
  // Accesses six taps, accumulates four pixels into the tally
  pub fn sse_size6<T: Pixel>(
    rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>,
    tally: &mut [i64; MAX_LOOP_FILTER + 2], horizontal_p: bool, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    let shift = bd - 8;
    let flat = 1i32 << shift;
    for i in 0..4 {
      let (p2, p1, p0, q0, q1, q2, a): (
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        [i32; 4],
      ) = if horizontal_p {
        (
          rec[0][i].as_(),
          rec[1][i].as_(),
          rec[2][i].as_(),
          rec[3][i].as_(),
          rec[4][i].as_(),
          rec[5][i].as_(),
          [src[1][i].as_(), src[2][i].as_(), src[3][i].as_(), src[4][i].as_()],
        )
      } else {
        (
          rec[i][0].as_(),
          rec[i][1].as_(),
          rec[i][2].as_(),
          rec[i][3].as_(),
          rec[i][4].as_(),
          rec[i][5].as_(),
          [src[i][1].as_(), src[i][2].as_(), src[i][3].as_(), src[i][4].as_()],
        )
      };

      let sq0 = sq_diff(a[0], p1);
      let sq1 = sq_diff(a[1], p0);
      let sq2 = sq_diff(a[2], q0);
      let sq3 = sq_diff(a[3], q1);
      let sse_none = sq0 + sq1 + sq2 + sq3;
      tally[0] += sse_none;

      let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
      let adj = cmp::max(inner, cmp::max((p2 - p1).abs(), (q2 - q1).abs()));
      let bl = (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1);
      let mask = clamp(
        cmp::max(limit_to_level(adj, shift), blimit_to_level(bl, shift))
          as usize,
        1,
        MAX_LOOP_FILTER + 1,
      );
      if mask == MAX_LOOP_FILTER + 1 {
        continue;
      }

      if flat6(p2, p1, p0, q0, q1, q2) <= flat {
        let w = filter_wide6_4(p2, p1, p0, q0, q1, q2);
        let sse_w = sq_diff(a[0], w[0])
          + sq_diff(a[1], w[1])
          + sq_diff(a[2], w[2])
          + sq_diff(a[3], w[3]);
        tally[mask] += sse_w - sse_none;
      } else {
        let nhev = clamp(
          thresh_to_level(inner, shift) as usize,
          mask,
          MAX_LOOP_FILTER + 1,
        );
        let (d1, d2) = sse_narrow_deltas(
          p1, p0, q0, q1, a[0], a[1], a[2], a[3], sq0, sq1, sq2, sq3, mask,
          nhev, shift,
        );
        tally[mask] += d1;
        tally[nhev] += d2;
      }
    }
  }

  #[inline]
  fn flat8(
    p3: i32, p2: i32, p1: i32, p0: i32, q0: i32, q1: i32, q2: i32, q3: i32,
  ) -> i32 {
    cmp::max(
      (p1 - p0).abs(),
      cmp::max(
        (q1 - q0).abs(),
        cmp::max(
          (p2 - p0).abs(),
          cmp::max(
            (q2 - q0).abs(),
            cmp::max((p3 - p0).abs(), (q3 - q0).abs()),
          ),
        ),
      ),
    )
  }

  #[inline]
  fn deblock_size8_inner(
    [p3, p2, p1, p0, q0, q1, q2, q3]: [i32; 8], level: usize, bd: usize,
  ) -> Option<[i32; 6]> {
    let shift = bd - 8;
    let limit = (level as i32) << shift;
    let blimit = (3 * level as i32 + 4) << shift;
    let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
    let adj = cmp::max(
      inner,
      cmp::max(
        cmp::max((p3 - p2).abs(), (p2 - p1).abs()),
        cmp::max((q3 - q2).abs(), (q2 - q1).abs()),
      ),
    );
    let bl = (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1);
    if adj <= limit && bl <= blimit {
      let flat = 1i32 << shift;
      let thresh = (level as i32 >> 4) << shift;
      let x = if flat8(p3, p2, p1, p0, q0, q1, q2, q3) <= flat {
        filter_wide8_6(p3, p2, p1, p0, q0, q1, q2, q3)
      } else if inner <= thresh {
        let n = filter_narrow4_4(p1, p0, q0, q1, shift);
        [p2, n[0], n[1], n[2], n[3], q2]
      } else {
        let n = filter_narrow2_4(p1, p0, q0, q1, shift);
        [p2, n[0], n[1], n[2], n[3], q2]
      };
      Some(x)
    } else {
      None
    }
  }

  // Assumes rec[0] is set 4 taps back from the edge
  pub fn deblock_v_size8<T: Pixel>(
    rec: &mut PlaneRegionMut<'_, T>, level: usize, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    for y in 0..4 {
      let p = &rec[y];
      let vals = [
        p[0].as_(),
        p[1].as_(),
        p[2].as_(),
        p[3].as_(),
        p[4].as_(),
        p[5].as_(),
        p[6].as_(),
        p[7].as_(),
      ];
      if let Some(data) = deblock_size8_inner(vals, level, bd) {
        copy_horizontal(rec, 1, y, &data);
      }
    }
  }

  // Assumes rec[0] is set 4 taps back from the edge
  pub fn deblock_h_size8<T: Pixel>(
    rec: &mut PlaneRegionMut<'_, T>, level: usize, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    for x in 0..4 {
      let vals = [
        rec[0][x].as_(),
        rec[1][x].as_(),
        rec[2][x].as_(),
        rec[3][x].as_(),
        rec[4][x].as_(),
        rec[5][x].as_(),
        rec[6][x].as_(),
        rec[7][x].as_(),
      ];
      if let Some(data) = deblock_size8_inner(vals, level, bd) {
        copy_vertical(rec, x, 1, &data);
      }
    }
  }

  // Assumes rec[0] and src[0] are set 4 taps back from the edge.
  // Accesses eight taps, accumulates six pixels into the tally
  pub fn sse_size8<T: Pixel>(
    rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>,
    tally: &mut [i64; MAX_LOOP_FILTER + 2], horizontal_p: bool, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    let shift = bd - 8;
    let flat = 1i32 << shift;

    for i in 0..4 {
      let (p3, p2, p1, p0, q0, q1, q2, q3, a): (
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        [i32; 6],
      ) = if horizontal_p {
        (
          rec[0][i].as_(),
          rec[1][i].as_(),
          rec[2][i].as_(),
          rec[3][i].as_(),
          rec[4][i].as_(),
          rec[5][i].as_(),
          rec[6][i].as_(),
          rec[7][i].as_(),
          [
            src[1][i].as_(),
            src[2][i].as_(),
            src[3][i].as_(),
            src[4][i].as_(),
            src[5][i].as_(),
            src[6][i].as_(),
          ],
        )
      } else {
        (
          rec[i][0].as_(),
          rec[i][1].as_(),
          rec[i][2].as_(),
          rec[i][3].as_(),
          rec[i][4].as_(),
          rec[i][5].as_(),
          rec[i][6].as_(),
          rec[i][7].as_(),
          [
            src[i][1].as_(),
            src[i][2].as_(),
            src[i][3].as_(),
            src[i][4].as_(),
            src[i][5].as_(),
            src[i][6].as_(),
          ],
        )
      };

      let sq0 = sq_diff(a[0], p2);
      let sq1 = sq_diff(a[1], p1);
      let sq2 = sq_diff(a[2], p0);
      let sq3 = sq_diff(a[3], q0);
      let sq4 = sq_diff(a[4], q1);
      let sq5 = sq_diff(a[5], q2);
      let sse_none = sq0 + sq1 + sq2 + sq3 + sq4 + sq5;
      tally[0] += sse_none;

      let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
      let adj = cmp::max(
        inner,
        cmp::max(
          cmp::max((p3 - p2).abs(), (p2 - p1).abs()),
          cmp::max((q3 - q2).abs(), (q2 - q1).abs()),
        ),
      );
      let bl = (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1);
      let mask = clamp(
        cmp::max(limit_to_level(adj, shift), blimit_to_level(bl, shift))
          as usize,
        1,
        MAX_LOOP_FILTER + 1,
      );
      if mask == MAX_LOOP_FILTER + 1 {
        continue;
      }

      if flat8(p3, p2, p1, p0, q0, q1, q2, q3) <= flat {
        let w = filter_wide8_6(p3, p2, p1, p0, q0, q1, q2, q3);
        let sse_w = sq_diff(a[0], w[0])
          + sq_diff(a[1], w[1])
          + sq_diff(a[2], w[2])
          + sq_diff(a[3], w[3])
          + sq_diff(a[4], w[4])
          + sq_diff(a[5], w[5]);
        tally[mask] += sse_w - sse_none;
      } else {
        let nhev = clamp(
          thresh_to_level(inner, shift) as usize,
          mask,
          MAX_LOOP_FILTER + 1,
        );
        let (d1, d2) = sse_narrow_deltas(
          p1, p0, q0, q1, a[1], a[2], a[3], a[4], sq1, sq2, sq3, sq4, mask,
          nhev, shift,
        );
        tally[mask] += d1;
        tally[nhev] += d2;
      }
    }
  }

  #[inline]
  fn flat14_outer(
    p6: i32, p5: i32, p4: i32, p0: i32, q0: i32, q4: i32, q5: i32, q6: i32,
  ) -> i32 {
    cmp::max(
      (p4 - p0).abs(),
      cmp::max(
        (q4 - q0).abs(),
        cmp::max(
          (p5 - p0).abs(),
          cmp::max(
            (q5 - q0).abs(),
            cmp::max((p6 - p0).abs(), (q6 - q0).abs()),
          ),
        ),
      ),
    )
  }

  #[inline]
  fn deblock_size14_inner(
    [p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6]: [i32; 14],
    level: usize, bd: usize,
  ) -> Option<[i32; 12]> {
    let shift = bd - 8;
    let limit = (level as i32) << shift;
    let blimit = (3 * level as i32 + 4) << shift;
    let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
    let adj = cmp::max(
      inner,
      cmp::max(
        cmp::max((p3 - p2).abs(), (p2 - p1).abs()),
        cmp::max((q3 - q2).abs(), (q2 - q1).abs()),
      ),
    );
    let bl = (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1);
    if adj <= limit && bl <= blimit {
      let flat = 1i32 << shift;
      let thresh = (level as i32 >> 4) << shift;
      let x = if flat8(p3, p2, p1, p0, q0, q1, q2, q3) <= flat {
        if flat14_outer(p6, p5, p4, p0, q0, q4, q5, q6) <= flat {
          filter_wide14_12(
            p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6,
          )
        } else {
          let w = filter_wide8_6(p3, p2, p1, p0, q0, q1, q2, q3);
          [p5, p4, p3, w[0], w[1], w[2], w[3], w[4], w[5], q3, q4, q5]
        }
      } else if inner <= thresh {
        let n = filter_narrow4_4(p1, p0, q0, q1, shift);
        [p5, p4, p3, p2, n[0], n[1], n[2], n[3], q2, q3, q4, q5]
      } else {
        let n = filter_narrow2_4(p1, p0, q0, q1, shift);
        [p5, p4, p3, p2, n[0], n[1], n[2], n[3], q2, q3, q4, q5]
      };
      Some(x)
    } else {
      None
    }
  }

  // Assumes rec[0] is set 7 taps back from the edge
  pub fn deblock_v_size14<T: Pixel>(
    rec: &mut PlaneRegionMut<'_, T>, level: usize, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    for y in 0..4 {
      let p = &rec[y];
      let vals = [
        p[0].as_(),
        p[1].as_(),
        p[2].as_(),
        p[3].as_(),
        p[4].as_(),
        p[5].as_(),
        p[6].as_(),
        p[7].as_(),
        p[8].as_(),
        p[9].as_(),
        p[10].as_(),
        p[11].as_(),
        p[12].as_(),
        p[13].as_(),
      ];
      if let Some(data) = deblock_size14_inner(vals, level, bd) {
        copy_horizontal(rec, 1, y, &data);
      }
    }
  }

  // Assumes rec[0] is set 7 taps back from the edge
  pub fn deblock_h_size14<T: Pixel>(
    rec: &mut PlaneRegionMut<'_, T>, level: usize, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    for x in 0..4 {
      let vals = [
        rec[0][x].as_(),
        rec[1][x].as_(),
        rec[2][x].as_(),
        rec[3][x].as_(),
        rec[4][x].as_(),
        rec[5][x].as_(),
        rec[6][x].as_(),
        rec[7][x].as_(),
        rec[8][x].as_(),
        rec[9][x].as_(),
        rec[10][x].as_(),
        rec[11][x].as_(),
        rec[12][x].as_(),
        rec[13][x].as_(),
      ];
      if let Some(data) = deblock_size14_inner(vals, level, bd) {
        copy_vertical(rec, x, 1, &data);
      }
    }
  }

  // Assumes rec[0] and src[0] are set 7 taps back from the edge.
  // Accesses fourteen taps, accumulates twelve pixels into the tally
  pub fn sse_size14<T: Pixel>(
    rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>,
    tally: &mut [i64; MAX_LOOP_FILTER + 2], horizontal_p: bool, bd: usize,
    _cpu: CpuFeatureLevel,
  ) {
    let shift = bd - 8;
    let flat = 1i32 << shift;
    for i in 0..4 {
      let (p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, a) =
        if horizontal_p {
          (
            rec[0][i].as_(),
            rec[1][i].as_(),
            rec[2][i].as_(),
            rec[3][i].as_(),
            rec[4][i].as_(),
            rec[5][i].as_(),
            rec[6][i].as_(),
            rec[7][i].as_(),
            rec[8][i].as_(),
            rec[9][i].as_(),
            rec[10][i].as_(),
            rec[11][i].as_(),
            rec[12][i].as_(),
            rec[13][i].as_(),
            [
              src[1][i].as_(),
              src[2][i].as_(),
              src[3][i].as_(),
              src[4][i].as_(),
              src[5][i].as_(),
              src[6][i].as_(),
              src[7][i].as_(),
              src[8][i].as_(),
              src[9][i].as_(),
              src[10][i].as_(),
              src[11][i].as_(),
              src[12][i].as_(),
            ],
          )
        } else {
          (
            rec[i][0].as_(),
            rec[i][1].as_(),
            rec[i][2].as_(),
            rec[i][3].as_(),
            rec[i][4].as_(),
            rec[i][5].as_(),
            rec[i][6].as_(),
            rec[i][7].as_(),
            rec[i][8].as_(),
            rec[i][9].as_(),
            rec[i][10].as_(),
            rec[i][11].as_(),
            rec[i][12].as_(),
            rec[i][13].as_(),
            [
              src[i][1].as_(),
              src[i][2].as_(),
              src[i][3].as_(),
              src[i][4].as_(),
              src[i][5].as_(),
              src[i][6].as_(),
              src[i][7].as_(),
              src[i][8].as_(),
              src[i][9].as_(),
              src[i][10].as_(),
              src[i][11].as_(),
              src[i][12].as_(),
            ],
          )
        };

      let sq0 = sq_diff(a[0], p5);
      let sq1 = sq_diff(a[1], p4);
      let sq2 = sq_diff(a[2], p3);
      let sq3 = sq_diff(a[3], p2);
      let sq4 = sq_diff(a[4], p1);
      let sq5 = sq_diff(a[5], p0);
      let sq6 = sq_diff(a[6], q0);
      let sq7 = sq_diff(a[7], q1);
      let sq8 = sq_diff(a[8], q2);
      let sq9 = sq_diff(a[9], q3);
      let sq10 = sq_diff(a[10], q4);
      let sq11 = sq_diff(a[11], q5);
      let sse_mid6 = sq3 + sq4 + sq5 + sq6 + sq7 + sq8;
      let sse_none = (sq0 + sq1 + sq2) + sse_mid6 + (sq9 + sq10 + sq11);
      tally[0] += sse_none;

      let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
      let adj = cmp::max(
        inner,
        cmp::max(
          cmp::max((p3 - p2).abs(), (p2 - p1).abs()),
          cmp::max((q3 - q2).abs(), (q2 - q1).abs()),
        ),
      );
      let bl = (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1);
      let mask = clamp(
        cmp::max(limit_to_level(adj, shift), blimit_to_level(bl, shift))
          as usize,
        1,
        MAX_LOOP_FILTER + 1,
      );
      if mask == MAX_LOOP_FILTER + 1 {
        continue;
      }

      if flat8(p3, p2, p1, p0, q0, q1, q2, q3) <= flat {
        if flat14_outer(p6, p5, p4, p0, q0, q4, q5, q6) <= flat {
          let w = filter_wide14_12(
            p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6,
          );
          let sse_w14 = sq_diff(a[0], w[0])
            + sq_diff(a[1], w[1])
            + sq_diff(a[2], w[2])
            + sq_diff(a[3], w[3])
            + sq_diff(a[4], w[4])
            + sq_diff(a[5], w[5])
            + sq_diff(a[6], w[6])
            + sq_diff(a[7], w[7])
            + sq_diff(a[8], w[8])
            + sq_diff(a[9], w[9])
            + sq_diff(a[10], w[10])
            + sq_diff(a[11], w[11]);
          tally[mask] += sse_w14 - sse_none;
        } else {
          let w = filter_wide8_6(p3, p2, p1, p0, q0, q1, q2, q3);
          let sse_w8_mid = sq_diff(a[3], w[0])
            + sq_diff(a[4], w[1])
            + sq_diff(a[5], w[2])
            + sq_diff(a[6], w[3])
            + sq_diff(a[7], w[4])
            + sq_diff(a[8], w[5]);
          tally[mask] += sse_w8_mid - sse_mid6;
        }
      } else {
        let nhev = clamp(
          thresh_to_level(inner, shift) as usize,
          mask,
          MAX_LOOP_FILTER + 1,
        );
        let (d1, d2) = sse_narrow_deltas(
          p1, p0, q0, q1, a[4], a[5], a[6], a[7], sq4, sq5, sq6, sq7, mask,
          nhev, shift,
        );
        tally[mask] += d1;
        tally[nhev] += d2;
      }
    }
  }
}

fn filter_v_edge<T: Pixel>(
  deblock: &DeblockState, blocks: &TileBlocks, bo: TileBlockOffset,
  p: &mut PlaneRegionMut<T>, pli: usize, bd: usize, xdec: usize, ydec: usize,
  cpu: CpuFeatureLevel,
) {
  let block = &blocks[bo];
  let txsize = if pli == 0 {
    block.txsize
  } else {
    block.bsize.largest_chroma_tx_size(xdec, ydec)
  };
  let tx_edge = (bo.0.x >> xdec) & (txsize.width_mi() - 1) == 0;
  if tx_edge {
    let prev_block = deblock_left(blocks, bo, &p.as_const());
    let block_edge = bo.0.x & (block.n4_w as usize - 1) == 0;
    let filter_size =
      deblock_size(block, prev_block, &p.as_const(), pli, true, block_edge);
    if filter_size > 0 {
      let level = deblock_level(deblock, block, prev_block, pli, true);
      if level > 0 {
        let po = bo.plane_offset(p.plane_cfg);
        let mut plane_region = p.subregion_mut(Area::Rect {
          x: po.x - (filter_size >> 1) as isize,
          y: po.y,
          width: filter_size,
          height: 4,
        });
        match filter_size {
          4 => {
            deblock_v_size4(&mut plane_region, level, bd, cpu);
          }
          6 => {
            deblock_v_size6(&mut plane_region, level, bd, cpu);
          }
          8 => {
            deblock_v_size8(&mut plane_region, level, bd, cpu);
          }
          14 => {
            deblock_v_size14(&mut plane_region, level, bd, cpu);
          }
          _ => unreachable!(),
        }
      }
    }
  }
}

fn sse_v_edge<T: Pixel>(
  blocks: &TileBlocks, bo: TileBlockOffset, rec_plane: &PlaneRegion<T>,
  src_plane: &PlaneRegion<T>, tally: &mut [i64; MAX_LOOP_FILTER + 2],
  pli: usize, bd: usize, xdec: usize, ydec: usize, cpu: CpuFeatureLevel,
) {
  let block = &blocks[bo];
  let txsize = if pli == 0 {
    block.txsize
  } else {
    block.bsize.largest_chroma_tx_size(xdec, ydec)
  };
  let tx_edge = (bo.0.x >> xdec) & (txsize.width_mi() - 1) == 0;
  if tx_edge {
    let prev_block = deblock_left(blocks, bo, rec_plane);
    let block_edge = bo.0.x & (block.n4_w as usize - 1) == 0;
    let filter_size =
      deblock_size(block, prev_block, rec_plane, pli, true, block_edge);
    if filter_size > 0 {
      let po = bo.plane_offset(rec_plane.plane_cfg); // rec and src have identical subsampling
      let rec_region = rec_plane.subregion(Area::Rect {
        x: po.x - (filter_size >> 1) as isize,
        y: po.y,
        width: filter_size,
        height: 4,
      });
      let src_region = src_plane.subregion(Area::Rect {
        x: po.x - (filter_size >> 1) as isize,
        y: po.y,
        width: filter_size,
        height: 4,
      });
      match filter_size {
        4 => {
          sse_size4(&rec_region, &src_region, tally, false, bd, cpu);
        }
        6 => {
          sse_size6(&rec_region, &src_region, tally, false, bd, cpu);
        }
        8 => {
          sse_size8(&rec_region, &src_region, tally, false, bd, cpu);
        }
        14 => {
          sse_size14(&rec_region, &src_region, tally, false, bd, cpu);
        }
        _ => unreachable!(),
      }
    }
  }
}

fn filter_h_edge<T: Pixel>(
  deblock: &DeblockState, blocks: &TileBlocks, bo: TileBlockOffset,
  p: &mut PlaneRegionMut<T>, pli: usize, bd: usize, xdec: usize, ydec: usize,
  cpu: CpuFeatureLevel,
) {
  let block = &blocks[bo];
  let txsize = if pli == 0 {
    block.txsize
  } else {
    block.bsize.largest_chroma_tx_size(xdec, ydec)
  };
  let tx_edge = (bo.0.y >> ydec) & (txsize.height_mi() - 1) == 0;
  if tx_edge {
    let prev_block = deblock_up(blocks, bo, &p.as_const());
    let block_edge = bo.0.y & (block.n4_h as usize - 1) == 0;
    let filter_size =
      deblock_size(block, prev_block, &p.as_const(), pli, false, block_edge);
    if filter_size > 0 {
      let level = deblock_level(deblock, block, prev_block, pli, false);
      if level > 0 {
        let po = bo.plane_offset(p.plane_cfg);
        let mut plane_region = p.subregion_mut(Area::Rect {
          x: po.x,
          y: po.y - (filter_size >> 1) as isize,
          width: 4,
          height: filter_size,
        });
        match filter_size {
          4 => {
            deblock_h_size4(&mut plane_region, level, bd, cpu);
          }
          6 => {
            deblock_h_size6(&mut plane_region, level, bd, cpu);
          }
          8 => {
            deblock_h_size8(&mut plane_region, level, bd, cpu);
          }
          14 => {
            deblock_h_size14(&mut plane_region, level, bd, cpu);
          }
          _ => unreachable!(),
        }
      }
    }
  }
}

fn sse_h_edge<T: Pixel>(
  blocks: &TileBlocks, bo: TileBlockOffset, rec_plane: &PlaneRegion<T>,
  src_plane: &PlaneRegion<T>, tally: &mut [i64; MAX_LOOP_FILTER + 2],
  pli: usize, bd: usize, xdec: usize, ydec: usize, cpu: CpuFeatureLevel,
) {
  let block = &blocks[bo];
  let txsize = if pli == 0 {
    block.txsize
  } else {
    block.bsize.largest_chroma_tx_size(xdec, ydec)
  };
  let tx_edge = (bo.0.y >> ydec) & (txsize.height_mi() - 1) == 0;
  if tx_edge {
    let prev_block = deblock_up(blocks, bo, rec_plane);
    let block_edge = bo.0.y & (block.n4_h as usize - 1) == 0;
    let filter_size =
      deblock_size(block, prev_block, rec_plane, pli, true, block_edge);
    if filter_size > 0 {
      let po = bo.plane_offset(rec_plane.plane_cfg); // rec and src have identical subsampling
      let rec_region = rec_plane.subregion(Area::Rect {
        x: po.x,
        y: po.y - (filter_size >> 1) as isize,
        width: 4,
        height: filter_size,
      });
      let src_region = src_plane.subregion(Area::Rect {
        x: po.x,
        y: po.y - (filter_size >> 1) as isize,
        width: 4,
        height: filter_size,
      });

      match filter_size {
        4 => {
          sse_size4(&rec_region, &src_region, tally, true, bd, cpu);
        }
        6 => {
          sse_size6(&rec_region, &src_region, tally, true, bd, cpu);
        }
        8 => {
          sse_size8(&rec_region, &src_region, tally, true, bd, cpu);
        }
        14 => {
          sse_size14(&rec_region, &src_region, tally, true, bd, cpu);
        }
        _ => unreachable!(),
      }
    }
  }
}

// Deblocks all edges, vertical and horizontal, in a single plane
#[profiling::function]
pub fn deblock_plane<T: Pixel>(
  deblock: &DeblockState, p: &mut PlaneRegionMut<T>, pli: usize,
  blocks: &TileBlocks, crop_w: usize, crop_h: usize, bd: usize,
  cpu: CpuFeatureLevel,
) {
  let xdec = p.plane_cfg.xdec;
  let ydec = p.plane_cfg.ydec;
  assert!(xdec <= 1 && ydec <= 1);

  match pli {
    0 => {
      if deblock.levels[0] == 0 && deblock.levels[1] == 0 {
        return;
      }
    }
    1 => {
      if deblock.levels[2] == 0 {
        return;
      }
    }
    2 => {
      if deblock.levels[3] == 0 {
        return;
      }
    }
    _ => return,
  }

  let rect = p.rect();
  let cols = (cmp::min(
    blocks.cols(),
    ((crop_w - rect.x as usize) + MI_SIZE - 1) >> MI_SIZE_LOG2,
  ) + (1 << xdec >> 1))
    >> xdec
    << xdec; // Clippy can go suck an egg
  let rows = (cmp::min(
    blocks.rows(),
    ((crop_h - rect.y as usize) + MI_SIZE - 1) >> MI_SIZE_LOG2,
  ) + (1 << ydec >> 1))
    >> ydec
    << ydec; // Clippy can go suck an egg

  // vertical edge filtering leads horizontal by one full MI-sized
  // row (and horizontal filtering doesn't happen along the upper
  // edge).  Unroll to avoid corner-cases.
  if rows > 0 {
    for x in (1 << xdec..cols).step_by(1 << xdec) {
      filter_v_edge(
        deblock,
        blocks,
        TileBlockOffset(BlockOffset { x, y: 0 }),
        p,
        pli,
        bd,
        xdec,
        ydec,
        cpu,
      );
    }
    if rows > 1 << ydec {
      for x in (1 << xdec..cols).step_by(1 << xdec) {
        filter_v_edge(
          deblock,
          blocks,
          TileBlockOffset(BlockOffset { x, y: 1 << ydec }),
          p,
          pli,
          bd,
          xdec,
          ydec,
          cpu,
        );
      }
    }
  }

  // filter rows where vertical and horizontal edge filtering both
  // happen (horizontal edge filtering lags vertical by one row).
  for y in ((2 << ydec)..rows).step_by(1 << ydec) {
    // Check for vertical edge at first MI block boundary on this row
    if cols > 1 << xdec {
      filter_v_edge(
        deblock,
        blocks,
        TileBlockOffset(BlockOffset { x: 1 << xdec, y }),
        p,
        pli,
        bd,
        xdec,
        ydec,
        cpu,
      );
    }
    // run the rest of the row with both vertical and horizontal edge filtering.
    // Horizontal lags vertical edge by one row and two columns.
    for x in (2 << xdec..cols).step_by(1 << xdec) {
      filter_v_edge(
        deblock,
        blocks,
        TileBlockOffset(BlockOffset { x, y }),
        p,
        pli,
        bd,
        xdec,
        ydec,
        cpu,
      );
      filter_h_edge(
        deblock,
        blocks,
        TileBlockOffset(BlockOffset {
          x: x - (2 << xdec),
          y: y - (1 << ydec),
        }),
        p,
        pli,
        bd,
        xdec,
        ydec,
        cpu,
      );
    }
    // ..and the last two horizontal edges for the row
    if cols >= 2 << xdec {
      filter_h_edge(
        deblock,
        blocks,
        TileBlockOffset(BlockOffset {
          x: cols - (2 << xdec),
          y: y - (1 << ydec),
        }),
        p,
        pli,
        bd,
        xdec,
        ydec,
        cpu,
      );
    }
    if cols >= 1 << xdec {
      filter_h_edge(
        deblock,
        blocks,
        TileBlockOffset(BlockOffset {
          x: cols - (1 << xdec),
          y: y - (1 << ydec),
        }),
        p,
        pli,
        bd,
        xdec,
        ydec,
        cpu,
      );
    }
  }

  // Last horizontal row, vertical is already complete
  if rows > 1 << ydec {
    for x in (0..cols).step_by(1 << xdec) {
      filter_h_edge(
        deblock,
        blocks,
        TileBlockOffset(BlockOffset { x, y: rows - (1 << ydec) }),
        p,
        pli,
        bd,
        xdec,
        ydec,
        cpu,
      );
    }
  }
}

// sse count of all edges in a single plane, accumulates into vertical and horizontal counts
fn sse_plane<T: Pixel>(
  rec: &PlaneRegion<T>, src: &PlaneRegion<T>,
  v_sse: &mut [i64; MAX_LOOP_FILTER + 2],
  h_sse: &mut [i64; MAX_LOOP_FILTER + 2], pli: usize, blocks: &TileBlocks,
  crop_w: usize, crop_h: usize, bd: usize, cpu: CpuFeatureLevel,
) {
  let xdec = rec.plane_cfg.xdec;
  let ydec = rec.plane_cfg.ydec;
  assert!(xdec <= 1 && ydec <= 1);
  let rect = rec.rect();
  let cols = (cmp::min(
    blocks.cols(),
    (crop_w - rect.x as usize + MI_SIZE - 1) >> MI_SIZE_LOG2,
  ) + (1 << xdec >> 1))
    >> xdec
    << xdec; // Clippy can go suck an egg
  let rows = (cmp::min(
    blocks.rows(),
    (crop_h - rect.y as usize + MI_SIZE - 1) >> MI_SIZE_LOG2,
  ) + (1 << ydec >> 1))
    >> ydec
    << ydec; // Clippy can go suck an egg

  // No horizontal edge filtering along top of frame
  for x in (1 << xdec..cols).step_by(1 << xdec) {
    sse_v_edge(
      blocks,
      TileBlockOffset(BlockOffset { x, y: 0 }),
      rec,
      src,
      v_sse,
      pli,
      bd,
      xdec,
      ydec,
      cpu,
    );
  }

  // Unlike actual filtering, we're counting horizontal and vertical
  // as separable cases.  No need to lag the horizontal processing
  // behind vertical.
  for y in (1 << ydec..rows).step_by(1 << ydec) {
    // No vertical filtering along left edge of frame
    sse_h_edge(
      blocks,
      TileBlockOffset(BlockOffset { x: 0, y }),
      rec,
      src,
      h_sse,
      pli,
      bd,
      xdec,
      ydec,
      cpu,
    );
    for x in (1 << xdec..cols).step_by(1 << xdec) {
      sse_v_edge(
        blocks,
        TileBlockOffset(BlockOffset { x, y }),
        rec,
        src,
        v_sse,
        pli,
        bd,
        xdec,
        ydec,
        cpu,
      );
      sse_h_edge(
        blocks,
        TileBlockOffset(BlockOffset { x, y }),
        rec,
        src,
        h_sse,
        pli,
        bd,
        xdec,
        ydec,
        cpu,
      );
    }
  }
}

// Deblocks all edges in all planes of a frame
#[profiling::function]
pub fn deblock_filter_frame<T: Pixel>(
  deblock: &DeblockState, tile: &mut TileMut<T>, blocks: &TileBlocks,
  crop_w: usize, crop_h: usize, bd: usize, planes: usize,
  cpu: CpuFeatureLevel,
) {
  tile.planes[..planes].par_iter_mut().enumerate().for_each(|(pli, plane)| {
    deblock_plane(deblock, plane, pli, blocks, crop_w, crop_h, bd, cpu);
  });
}

fn sse_optimize<T: Pixel>(
  rec: &Tile<T>, input: &Tile<T>, blocks: &TileBlocks, crop_w: usize,
  crop_h: usize, bd: usize, monochrome: bool, cpu: CpuFeatureLevel,
) -> [u8; 4] {
  // i64 allows us to accumulate a total of ~ 35 bits worth of pixels
  assert!(
    ILog::ilog(input.planes[0].plane_cfg.width)
      + ILog::ilog(input.planes[0].plane_cfg.height)
      < 35
  );
  let mut level = [0; 4];
  let planes = if monochrome { 1 } else { MAX_PLANES };

  for pli in 0..planes {
    let mut v_tally: [i64; MAX_LOOP_FILTER + 2] = [0; MAX_LOOP_FILTER + 2];
    let mut h_tally: [i64; MAX_LOOP_FILTER + 2] = [0; MAX_LOOP_FILTER + 2];

    sse_plane(
      &rec.planes[pli],
      &input.planes[pli],
      &mut v_tally,
      &mut h_tally,
      pli,
      blocks,
      crop_w,
      crop_h,
      bd,
      cpu,
    );

    for i in 1..=MAX_LOOP_FILTER {
      v_tally[i] += v_tally[i - 1];
      h_tally[i] += h_tally[i - 1];
    }

    match pli {
      0 => {
        let mut best_v = 999;
        let mut best_h = 999;
        for i in 0..=MAX_LOOP_FILTER {
          if best_v == 999 || v_tally[best_v] > v_tally[i] {
            best_v = i;
          };
          if best_h == 999 || h_tally[best_h] > h_tally[i] {
            best_h = i;
          };
        }
        level[0] = best_v as u8;
        level[1] = best_h as u8;
      }
      1 | 2 => {
        let mut best = 999;
        for i in 0..=MAX_LOOP_FILTER {
          if best == 999
            || v_tally[best] + h_tally[best] > v_tally[i] + h_tally[i]
          {
            best = i;
          };
        }
        level[pli + 1] = best as u8;
      }
      _ => unreachable!(),
    }
  }
  level
}

#[profiling::function]
pub fn deblock_filter_optimize<T: Pixel, U: Pixel>(
  fi: &FrameInvariants<T>, rec: &Tile<U>, input: &Tile<U>,
  blocks: &TileBlocks, crop_w: usize, crop_h: usize,
) -> [u8; 4] {
  if fi.config.speed_settings.fast_deblock {
    let q = ac_q(fi.base_q_idx, 0, fi.sequence.bit_depth).get() as i32;
    let level = clamp(
      match fi.sequence.bit_depth {
        8 => {
          if fi.frame_type == FrameType::KEY {
            (q * 17563 - 421_574 + (1 << 18 >> 1)) >> 18
          } else {
            (q * 6017 + 650_707 + (1 << 18 >> 1)) >> 18
          }
        }
        10 => {
          if fi.frame_type == FrameType::KEY {
            ((q * 20723 + 4_060_632 + (1 << 20 >> 1)) >> 20) - 4
          } else {
            (q * 20723 + 4_060_632 + (1 << 20 >> 1)) >> 20
          }
        }
        12 => {
          if fi.frame_type == FrameType::KEY {
            ((q * 20723 + 16_242_526 + (1 << 22 >> 1)) >> 22) - 4
          } else {
            (q * 20723 + 16_242_526 + (1 << 22 >> 1)) >> 22
          }
        }
        _ => unreachable!(),
      },
      0,
      MAX_LOOP_FILTER as i32,
    ) as u8;
    [level; 4]
  } else {
    // Deblocking happens in 4x4 (luma) units; luma x,y are clipped to
    // the *crop frame* of the entire frame by 4x4 block.
    sse_optimize(
      rec,
      input,
      blocks,
      crop_w,
      crop_h,
      fi.sequence.bit_depth,
      fi.sequence.chroma_sampling == Cs400,
      fi.cpu_feature_level,
    )
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::api::EncoderConfig;
  use crate::color::ChromaSampling;
  use crate::encoder::{FrameState, Sequence};
  use crate::frame::{AsRegion, Plane};
  use crate::partition::BlockSize;
  use crate::transform::TxSize;
  use std::sync::Arc;

  struct Lcg(u64);
  impl Lcg {
    fn next(&mut self) -> u64 {
      self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
      self.0 >> 16
    }
    fn pix(&mut self, max_val: i32) -> i32 {
      (self.next() % (max_val as u64 + 1)) as i32
    }
  }

  /// Independent direct AV1 §7.14 reference (no threshold inversion,
  /// no telescoping, no mul-hi /3, no outer-tap cancellation) for testing
  /// both `rust::*` and dispatched SIMD tiers.
  fn ref_clamp_s(x: i32, s: usize) -> i32 {
    clamp(x, -128 << s, (128 << s) - 1)
  }

  fn ref_clamp_p(x: i32, s: usize) -> i32 {
    clamp(x, 0, (256 << s) - 1)
  }

  fn ref_narrow2(p1: i32, p0: i32, q0: i32, q1: i32, s: usize) -> [i32; 4] {
    let f0 = ref_clamp_s(p1 - q1, s);
    let f = ref_clamp_s(f0 + 3 * (q0 - p0), s);
    let f1 = ref_clamp_s(f + 4, s) >> 3;
    let f2 = ref_clamp_s(f + 3, s) >> 3;
    [p1, ref_clamp_p(p0 + f2, s), ref_clamp_p(q0 - f1, s), q1]
  }

  fn ref_narrow4(p1: i32, p0: i32, q0: i32, q1: i32, s: usize) -> [i32; 4] {
    let f = ref_clamp_s(3 * (q0 - p0), s);
    let f1 = ref_clamp_s(f + 4, s) >> 3;
    let f2 = ref_clamp_s(f + 3, s) >> 3;
    let f3 = (f1 + 1) >> 1;
    [
      ref_clamp_p(p1 + f3, s),
      ref_clamp_p(p0 + f2, s),
      ref_clamp_p(q0 - f1, s),
      ref_clamp_p(q1 - f3, s),
    ]
  }

  fn ref_deblock_line(
    size: usize, t: &[i32], level: usize, bd: usize,
  ) -> Vec<i32> {
    let s = bd - 8;
    let lim_lvl = |d: i32| (d + (1 << s) - 1) >> s;
    let blim_lvl = |b: i32| (((b + (1 << s) - 1) >> s) - 2) / 3;
    let thr_lvl = |d: i32| ((d + (1 << s) - 1) >> s) << 4;
    let flat = 1i32 << s;
    let lv = level as i32;

    match size {
      4 => {
        let [p1, p0, q0, q1] = [t[0], t[1], t[2], t[3]];
        let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
        let mask = cmp::max(
          lim_lvl(inner),
          blim_lvl((p0 - q0).abs() * 2 + (p1 - q1).abs() / 2),
        );
        if mask <= lv {
          if thr_lvl(inner) <= lv {
            ref_narrow4(p1, p0, q0, q1, s).to_vec()
          } else {
            ref_narrow2(p1, p0, q0, q1, s).to_vec()
          }
        } else {
          vec![p1, p0, q0, q1]
        }
      }
      6 => {
        let [p2, p1, p0, q0, q1, q2] = [t[0], t[1], t[2], t[3], t[4], t[5]];
        let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
        let adj = cmp::max(inner, cmp::max((p2 - p1).abs(), (q2 - q1).abs()));
        let mask = cmp::max(
          lim_lvl(adj),
          blim_lvl((p0 - q0).abs() * 2 + (p1 - q1).abs() / 2),
        );
        if mask <= lv {
          let f6 = cmp::max(inner, cmp::max((p2 - p0).abs(), (q2 - q0).abs()));
          if f6 <= flat {
            vec![
              (p2 * 3 + p1 * 2 + p0 * 2 + q0 + 4) >> 3,
              (p2 + p1 * 2 + p0 * 2 + q0 * 2 + q1 + 4) >> 3,
              (p1 + p0 * 2 + q0 * 2 + q1 * 2 + q2 + 4) >> 3,
              (p0 + q0 * 2 + q1 * 2 + q2 * 3 + 4) >> 3,
            ]
          } else if thr_lvl(inner) <= lv {
            ref_narrow4(p1, p0, q0, q1, s).to_vec()
          } else {
            ref_narrow2(p1, p0, q0, q1, s).to_vec()
          }
        } else {
          vec![p1, p0, q0, q1]
        }
      }
      8 => {
        let [p3, p2, p1, p0, q0, q1, q2, q3] =
          [t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]];
        let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
        let adj = cmp::max(
          inner,
          cmp::max(
            cmp::max((p3 - p2).abs(), (p2 - p1).abs()),
            cmp::max((q3 - q2).abs(), (q2 - q1).abs()),
          ),
        );
        let mask = cmp::max(
          lim_lvl(adj),
          blim_lvl((p0 - q0).abs() * 2 + (p1 - q1).abs() / 2),
        );
        if mask <= lv {
          let f8 = cmp::max(
            inner,
            cmp::max(
              cmp::max((p2 - p0).abs(), (q2 - q0).abs()),
              cmp::max((p3 - p0).abs(), (q3 - q0).abs()),
            ),
          );
          if f8 <= flat {
            vec![
              (p3 * 3 + p2 * 2 + p1 + p0 + q0 + 4) >> 3,
              (p3 * 2 + p2 + p1 * 2 + p0 + q0 + q1 + 4) >> 3,
              (p3 + p2 + p1 + p0 * 2 + q0 + q1 + q2 + 4) >> 3,
              (p2 + p1 + p0 + q0 * 2 + q1 + q2 + q3 + 4) >> 3,
              (p1 + p0 + q0 + q1 * 2 + q2 + q3 * 2 + 4) >> 3,
              (p0 + q0 + q1 + q2 * 2 + q3 * 3 + 4) >> 3,
            ]
          } else {
            let n = if thr_lvl(inner) <= lv {
              ref_narrow4(p1, p0, q0, q1, s)
            } else {
              ref_narrow2(p1, p0, q0, q1, s)
            };
            vec![p2, n[0], n[1], n[2], n[3], q2]
          }
        } else {
          vec![p2, p1, p0, q0, q1, q2]
        }
      }
      14 => {
        let [p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6] = [
          t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10],
          t[11], t[12], t[13],
        ];
        let inner = cmp::max((p1 - p0).abs(), (q1 - q0).abs());
        let adj = cmp::max(
          inner,
          cmp::max(
            cmp::max((p3 - p2).abs(), (p2 - p1).abs()),
            cmp::max((q3 - q2).abs(), (q2 - q1).abs()),
          ),
        );
        let mask = cmp::max(
          lim_lvl(adj),
          blim_lvl((p0 - q0).abs() * 2 + (p1 - q1).abs() / 2),
        );
        if mask <= lv {
          let f8 = cmp::max(
            inner,
            cmp::max(
              cmp::max((p2 - p0).abs(), (q2 - q0).abs()),
              cmp::max((p3 - p0).abs(), (q3 - q0).abs()),
            ),
          );
          if f8 <= flat {
            let f14 = cmp::max(
              cmp::max((p4 - p0).abs(), (q4 - q0).abs()),
              cmp::max(
                cmp::max((p5 - p0).abs(), (q5 - q0).abs()),
                cmp::max((p6 - p0).abs(), (q6 - q0).abs()),
              ),
            );
            if f14 <= flat {
              vec![
                (p6 * 7 + p5 * 2 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + 8) >> 4,
                (p6 * 5
                  + p5 * 2
                  + p4 * 2
                  + p3 * 2
                  + p2
                  + p1
                  + p0
                  + q0
                  + q1
                  + 8)
                  >> 4,
                (p6 * 4
                  + p5
                  + p4 * 2
                  + p3 * 2
                  + p2 * 2
                  + p1
                  + p0
                  + q0
                  + q1
                  + q2
                  + 8)
                  >> 4,
                (p6 * 3
                  + p5
                  + p4
                  + p3 * 2
                  + p2 * 2
                  + p1 * 2
                  + p0
                  + q0
                  + q1
                  + q2
                  + q3
                  + 8)
                  >> 4,
                (p6 * 2
                  + p5
                  + p4
                  + p3
                  + p2 * 2
                  + p1 * 2
                  + p0 * 2
                  + q0
                  + q1
                  + q2
                  + q3
                  + q4
                  + 8)
                  >> 4,
                (p6
                  + p5
                  + p4
                  + p3
                  + p2
                  + p1 * 2
                  + p0 * 2
                  + q0 * 2
                  + q1
                  + q2
                  + q3
                  + q4
                  + q5
                  + 8)
                  >> 4,
                (p5
                  + p4
                  + p3
                  + p2
                  + p1
                  + p0 * 2
                  + q0 * 2
                  + q1 * 2
                  + q2
                  + q3
                  + q4
                  + q5
                  + q6
                  + 8)
                  >> 4,
                (p4
                  + p3
                  + p2
                  + p1
                  + p0
                  + q0 * 2
                  + q1 * 2
                  + q2 * 2
                  + q3
                  + q4
                  + q5
                  + q6 * 2
                  + 8)
                  >> 4,
                (p3
                  + p2
                  + p1
                  + p0
                  + q0
                  + q1 * 2
                  + q2 * 2
                  + q3 * 2
                  + q4
                  + q5
                  + q6 * 3
                  + 8)
                  >> 4,
                (p2
                  + p1
                  + p0
                  + q0
                  + q1
                  + q2 * 2
                  + q3 * 2
                  + q4 * 2
                  + q5
                  + q6 * 4
                  + 8)
                  >> 4,
                (p1
                  + p0
                  + q0
                  + q1
                  + q2
                  + q3 * 2
                  + q4 * 2
                  + q5 * 2
                  + q6 * 5
                  + 8)
                  >> 4,
                (p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 * 2 + q6 * 7 + 8) >> 4,
              ]
            } else {
              let w8 = ref_deblock_line(8, &t[3..11], level, bd);
              vec![
                p5, p4, p3, w8[0], w8[1], w8[2], w8[3], w8[4], w8[5], q3, q4,
                q5,
              ]
            }
          } else {
            let n = if thr_lvl(inner) <= lv {
              ref_narrow4(p1, p0, q0, q1, s)
            } else {
              ref_narrow2(p1, p0, q0, q1, s)
            };
            vec![p5, p4, p3, p2, n[0], n[1], n[2], n[3], q2, q3, q4, q5]
          }
        } else {
          vec![p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5]
        }
      }
      _ => unreachable!(),
    }
  }

  fn gen_line(rng: &mut Lcg, size: usize, bd: usize, mode: usize) -> Vec<i32> {
    let shift = bd - 8;
    let max_val = (1i32 << bd) - 1;
    let base = rng.pix(max_val);
    let mut v = vec![0i32; size];
    match mode % 8 {
      // Exact flat across all taps
      0 => {
        for x in &mut v {
          *x = (base + ((rng.next() % 3) as i32 - 1) * (1 << shift))
            .clamp(0, max_val);
        }
      }
      // Inner flat (<= flat), outer slightly above flat (triggers wide8 in size14)
      1 => {
        let mid = size / 2;
        for (k, x) in v.iter_mut().enumerate() {
          let dist = if k < mid { mid - 1 - k } else { k - mid };
          let d = if dist <= 3 {
            ((rng.next() % 3) as i32 - 1) * (1 << shift)
          } else {
            ((rng.next() % 21) as i32 - 10) * (1 << shift)
          };
          *x = (base + d).clamp(0, max_val);
        }
      }
      // Boundary around flat = 1 << shift (exact flat and flat + 1)
      2 => {
        let delta =
          if (mode / 8) % 2 == 0 { 1 << shift } else { (1 << shift) + 1 };
        for (k, x) in v.iter_mut().enumerate() {
          *x = if k == 0 || k == size - 1 {
            (base + delta).clamp(0, max_val)
          } else {
            base
          };
        }
      }
      // Narrow4 regime (gentle step at edge, low inner gradient)
      3 => {
        let step = 3 << shift;
        for (k, x) in v.iter_mut().enumerate() {
          let s = if k < size / 2 { -step } else { step };
          *x = (base + s + ((rng.next() % 3) as i32 - 1)).clamp(0, max_val);
        }
      }
      // Narrow2 / HEV regime (higher inner gradient)
      4 => {
        for x in &mut v {
          *x = (base + (((rng.next() % 25) as i32 - 12) << shift))
            .clamp(0, max_val);
        }
      }
      // Exact threshold boundary around limit / blimit / thresh
      5 => {
        let step = (rng.next() % 64) as i32;
        let d = (step << shift) + ((rng.next() % 3) as i32 - 1);
        for (k, x) in v.iter_mut().enumerate() {
          *x = if k < size / 2 {
            (max_val / 2 - d / 2).clamp(0, max_val)
          } else {
            (max_val / 2 + (d + 1) / 2).clamp(0, max_val)
          };
        }
      }
      // Pixel extremes (0 and max_val, tests clamping & u16 wide14 max 65528)
      6 => {
        for x in &mut v {
          *x = match rng.next() % 4 {
            0 => 0,
            1 => max_val,
            2 => 1,
            _ => max_val - 1,
          };
        }
      }
      // Uniform random
      _ => {
        for x in &mut v {
          *x = rng.pix(max_val);
        }
      }
    }
    v
  }

  fn test_kernels_for_pixel<T: Pixel>(bd: usize) {
    let mut rng = Lcg(0x1357_9bdf_2468_ace0 ^ (bd as u64));
    let max_cpu = CpuFeatureLevel::default();
    let cpus: Vec<CpuFeatureLevel> = CpuFeatureLevel::all()
      .iter()
      .copied()
      .filter(|&c| c <= max_cpu)
      .collect();

    for &size in &[4usize, 6, 8, 14] {
      let out_off = usize::from(size > 4);
      let out_len = if size == 4 { 4 } else { size - 2 };

      // Test both tight (exact-size, 0-padding) and padded planes to catch any OOB read.
      for &pad in &[0usize, 8] {
        for case_idx in 0..48 {
          let mut lines = Vec::with_capacity(4);
          let mut src_lines = Vec::with_capacity(4);
          for l in 0..4 {
            // Mix different modes across the 4 lanes to stress partial-mask blending!
            let mode = case_idx * 3 + l * 7;
            lines.push(gen_line(&mut rng, size, bd, mode));
            src_lines.push(gen_line(&mut rng, size, bd, mode + 1));
          }

          // ---- Vertical deblock ----
          for &level in &[0usize, 1, 7, 15, 16, 24, 31, 32, 48, 63] {
            let mut base_plane = Plane::<T>::new(size, 4, 0, 0, pad, pad);
            for y in 0..4 {
              let row_off = (base_plane.cfg.yorigin + y)
                * base_plane.cfg.stride
                + base_plane.cfg.xorigin;
              for x in 0..size {
                base_plane.data[row_off + x] = T::cast_from(lines[y][x]);
              }
            }

            // Verify against independent direct AV1 §7.14 reference
            let mut expected = base_plane.clone();
            for y in 0..4 {
              let ref_out = ref_deblock_line(size, &lines[y], level, bd);
              let row_off = (expected.cfg.yorigin + y) * expected.cfg.stride
                + expected.cfg.xorigin;
              for (k, &v) in ref_out.iter().enumerate() {
                expected.data[row_off + out_off + k] = T::cast_from(v);
              }
            }

            for &cpu in &cpus {
              let mut work = base_plane.clone();
              {
                let mut reg = work.as_region_mut();
                match size {
                  4 => deblock_v_size4(&mut reg, level, bd, cpu),
                  6 => deblock_v_size6(&mut reg, level, bd, cpu),
                  8 => deblock_v_size8(&mut reg, level, bd, cpu),
                  14 => deblock_v_size14(&mut reg, level, bd, cpu),
                  _ => unreachable!(),
                }
              }
              assert_eq!(
                work.data, expected.data,
                "deblock_v_size{size} mismatch bd={bd} level={level} cpu={cpu:?} pad={pad} case={case_idx}"
              );
            }
          }

          // ---- Horizontal deblock ----
          for &level in &[0usize, 1, 7, 15, 16, 24, 31, 32, 48, 63] {
            let mut base_plane = Plane::<T>::new(4, size, 0, 0, pad, pad);
            for y in 0..size {
              let row_off = (base_plane.cfg.yorigin + y)
                * base_plane.cfg.stride
                + base_plane.cfg.xorigin;
              for x in 0..4 {
                base_plane.data[row_off + x] = T::cast_from(lines[x][y]);
              }
            }

            let mut expected = base_plane.clone();
            for x in 0..4 {
              let ref_out = ref_deblock_line(size, &lines[x], level, bd);
              for (k, &v) in ref_out.iter().enumerate() {
                let row_off = (expected.cfg.yorigin + out_off + k)
                  * expected.cfg.stride
                  + expected.cfg.xorigin;
                expected.data[row_off + x] = T::cast_from(v);
              }
            }

            for &cpu in &cpus {
              let mut work = base_plane.clone();
              {
                let mut reg = work.as_region_mut();
                match size {
                  4 => deblock_h_size4(&mut reg, level, bd, cpu),
                  6 => deblock_h_size6(&mut reg, level, bd, cpu),
                  8 => deblock_h_size8(&mut reg, level, bd, cpu),
                  14 => deblock_h_size14(&mut reg, level, bd, cpu),
                  _ => unreachable!(),
                }
              }
              assert_eq!(
                work.data, expected.data,
                "deblock_h_size{size} mismatch bd={bd} level={level} cpu={cpu:?} pad={pad} case={case_idx}"
              );
            }
          }

          // ---- SSE vertical & horizontal ----
          for &horiz in &[false, true] {
            let (pw, ph) = if horiz { (4, size) } else { (size, 4) };
            let mut rec_plane = Plane::<T>::new(pw, ph, 0, 0, pad, pad);
            let mut src_plane = Plane::<T>::new(pw, ph, 0, 0, pad, pad);
            for l in 0..4 {
              for t in 0..size {
                let (x, y) = if horiz { (l, t) } else { (t, l) };
                let ro = (rec_plane.cfg.yorigin + y) * rec_plane.cfg.stride
                  + rec_plane.cfg.xorigin;
                let so = (src_plane.cfg.yorigin + y) * src_plane.cfg.stride
                  + src_plane.cfg.xorigin;
                rec_plane.data[ro + x] = T::cast_from(lines[l][t]);
                src_plane.data[so + x] = T::cast_from(src_lines[l][t]);
              }
            }

            // Exhaustive 64-level AV1 §7.14 SSE reference
            let mut ref_cum = [0i64; MAX_LOOP_FILTER + 1];
            for (lv, slot) in ref_cum.iter_mut().enumerate() {
              let mut acc = 0i64;
              for l in 0..4 {
                let out = if lv == 0 {
                  lines[l][out_off..out_off + out_len].to_vec()
                } else {
                  ref_deblock_line(size, &lines[l], lv, bd)
                };
                for k in 0..out_len {
                  let d = src_lines[l][out_off + k] - out[k];
                  acc += (d * d) as i64;
                }
              }
              *slot = acc;
            }

            let mut rust_tally = [0i64; MAX_LOOP_FILTER + 2];
            match size {
              4 => rust::sse_size4(
                &rec_plane.as_region(),
                &src_plane.as_region(),
                &mut rust_tally,
                horiz,
                bd,
                CpuFeatureLevel::RUST,
              ),
              6 => rust::sse_size6(
                &rec_plane.as_region(),
                &src_plane.as_region(),
                &mut rust_tally,
                horiz,
                bd,
                CpuFeatureLevel::RUST,
              ),
              8 => rust::sse_size8(
                &rec_plane.as_region(),
                &src_plane.as_region(),
                &mut rust_tally,
                horiz,
                bd,
                CpuFeatureLevel::RUST,
              ),
              14 => rust::sse_size14(
                &rec_plane.as_region(),
                &src_plane.as_region(),
                &mut rust_tally,
                horiz,
                bd,
                CpuFeatureLevel::RUST,
              ),
              _ => unreachable!(),
            }
            // Check rust prefix sum against exhaustive 64-level AV1 §7.14 spec
            let mut cum = rust_tally;
            for i in 1..=MAX_LOOP_FILTER {
              cum[i] += cum[i - 1];
            }
            assert_eq!(
              &cum[..=MAX_LOOP_FILTER],
              &ref_cum[..],
              "rust sse_size{size} spec mismatch bd={bd} horiz={horiz} case={case_idx}"
            );

            // Check every CpuFeatureLevel matches rust_tally on ALL 65 slots
            for &cpu in &cpus {
              let mut tally = [0i64; MAX_LOOP_FILTER + 2];
              match size {
                4 => sse_size4(
                  &rec_plane.as_region(),
                  &src_plane.as_region(),
                  &mut tally,
                  horiz,
                  bd,
                  cpu,
                ),
                6 => sse_size6(
                  &rec_plane.as_region(),
                  &src_plane.as_region(),
                  &mut tally,
                  horiz,
                  bd,
                  cpu,
                ),
                8 => sse_size8(
                  &rec_plane.as_region(),
                  &src_plane.as_region(),
                  &mut tally,
                  horiz,
                  bd,
                  cpu,
                ),
                14 => sse_size14(
                  &rec_plane.as_region(),
                  &src_plane.as_region(),
                  &mut tally,
                  horiz,
                  bd,
                  cpu,
                ),
                _ => unreachable!(),
              }
              assert_eq!(
                tally, rust_tally,
                "sse_size{size} tally mismatch bd={bd} horiz={horiz} cpu={cpu:?} pad={pad} case={case_idx}"
              );
            }
          }
        }
      }
    }
  }

  fn test_plane_and_optimize<T: Pixel>(
    bd: usize, width: usize, height: usize, chroma_sampling: ChromaSampling,
  ) {
    let config = Arc::new(EncoderConfig {
      width,
      height,
      bit_depth: bd,
      chroma_sampling,
      ..Default::default()
    });
    let sequence = Arc::new(Sequence::new(&config));
    let mut fi_rust =
      FrameInvariants::<T>::new(config.clone(), sequence.clone());
    fi_rust.cpu_feature_level = CpuFeatureLevel::RUST;

    let mut fb =
      FrameBlocks::new(fi_rust.sb_width * 16, fi_rust.sb_height * 16);
    for y in 0..fb.rows {
      for x in 0..fb.cols {
        let sel = ((x >> 1) + (y >> 1) * 3) % 4;
        let (bs, tx) = match sel {
          0 => (BlockSize::BLOCK_4X4, TxSize::TX_4X4),
          1 => (BlockSize::BLOCK_8X8, TxSize::TX_8X8),
          2 => (BlockSize::BLOCK_16X16, TxSize::TX_16X16),
          _ => (BlockSize::BLOCK_32X32, TxSize::TX_32X32),
        };
        let b = &mut fb[y][x];
        b.bsize = bs;
        b.txsize = tx;
        b.n4_w = bs.width_mi() as u8;
        b.n4_h = bs.height_mi() as u8;
        b.skip = false;
      }
    }
    let tb = fb.as_tile_blocks();

    let mut fs = FrameState::<T>::new(&fi_rust);
    let mut rng = Lcg(0xfeed_face_cafe_babe ^ (bd as u64) ^ (width as u64));
    let max_val = (1i32 << bd) - 1;
    let planes = if chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
    {
      let rec = Arc::get_mut(&mut fs.rec).unwrap();
      let inp = Arc::get_mut(&mut fs.input).unwrap();
      for p in 0..planes {
        let w = rec.planes[p].cfg.width;
        let h = rec.planes[p].cfg.height;
        let rs = rec.planes[p].cfg.stride;
        let rx = rec.planes[p].cfg.xorigin;
        let ry = rec.planes[p].cfg.yorigin;
        let is = inp.planes[p].cfg.stride;
        let ix = inp.planes[p].cfg.xorigin;
        let iy = inp.planes[p].cfg.yorigin;
        for y in 0..h {
          for x in 0..w {
            let v = if ((x / 8) ^ (y / 8)) & 1 == 0 {
              ((120 + ((x + y) & 7)) << (bd - 8)) as i32
            } else {
              rng.pix(max_val)
            };
            let v_inp = (v + ((rng.next() % 11) as i32 - 5)).clamp(0, max_val);
            rec.planes[p].data[(ry + y) * rs + rx + x] = T::cast_from(v);
            inp.planes[p].data[(iy + y) * is + ix + x] = T::cast_from(v_inp);
          }
        }
      }
    }

    let max_cpu = CpuFeatureLevel::default();
    let cpus: Vec<CpuFeatureLevel> = CpuFeatureLevel::all()
      .iter()
      .copied()
      .filter(|&c| c <= max_cpu)
      .collect();

    let ref_levels = fs.apply_tile_state_mut(|ts| {
      deblock_filter_optimize(
        &fi_rust,
        &ts.rec.as_const(),
        &ts.input_tile,
        &tb,
        width,
        height,
      )
    });

    for &cpu in &cpus {
      let mut fi = FrameInvariants::<T>::new(config.clone(), sequence.clone());
      fi.cpu_feature_level = cpu;
      let levels = fs.apply_tile_state_mut(|ts| {
        deblock_filter_optimize(
          &fi,
          &ts.rec.as_const(),
          &ts.input_tile,
          &tb,
          width,
          height,
        )
      });
      assert_eq!(
        levels, ref_levels,
        "deblock_filter_optimize mismatch bd={bd} {width}x{height} {chroma_sampling:?} cpu={cpu:?}"
      );
    }

    let deblock =
      DeblockState { levels: [24, 20, 18, 16], ..Default::default() };
    let orig_planes = fs.rec.planes.clone();
    let mut ref_planes = orig_planes.clone();
    for (pli, plane) in ref_planes.iter_mut().enumerate().take(planes) {
      let mut reg = plane.as_region_mut();
      deblock_plane(
        &deblock,
        &mut reg,
        pli,
        &tb,
        width,
        height,
        bd,
        CpuFeatureLevel::RUST,
      );
    }

    for &cpu in &cpus {
      let mut work_planes = orig_planes.clone();
      for (pli, plane) in work_planes.iter_mut().enumerate().take(planes) {
        let mut reg = plane.as_region_mut();
        deblock_plane(&deblock, &mut reg, pli, &tb, width, height, bd, cpu);
        assert_eq!(
          plane.data, ref_planes[pli].data,
          "deblock_plane mismatch pli={pli} bd={bd} {width}x{height} {chroma_sampling:?} cpu={cpu:?}"
        );
      }
    }
  }

  #[test]
  fn deblock_kernels_8bit() {
    test_kernels_for_pixel::<u8>(8);
  }

  #[test]
  fn deblock_kernels_10bit() {
    test_kernels_for_pixel::<u16>(10);
  }

  #[test]
  fn deblock_kernels_12bit() {
    test_kernels_for_pixel::<u16>(12);
  }

  #[test]
  fn deblock_plane_and_optimize_parity() {
    for &cs in &[
      ChromaSampling::Cs420,
      ChromaSampling::Cs422,
      ChromaSampling::Cs444,
      ChromaSampling::Cs400,
    ] {
      test_plane_and_optimize::<u8>(8, 70, 54, cs);
      test_plane_and_optimize::<u16>(10, 70, 54, cs);
    }
    test_plane_and_optimize::<u16>(12, 64, 64, ChromaSampling::Cs420);
  }
}
