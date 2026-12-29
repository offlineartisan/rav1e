// Copyright (c) 2019-2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::ptr;

use crate::context::MAX_LOOP_FILTER;
use crate::cpu_features::CpuFeatureLevel;
use crate::deblock::rust;
#[cfg(feature = "check_asm")]
use crate::frame::AsRegion;
use crate::tiling::{PlaneRegion, PlaneRegionMut};
use crate::util::{Pixel, PixelType};

type DeblockU8Fn =
  unsafe fn(dst: *mut u8, stride: usize, level: usize, bd: usize);
type DeblockU16Fn =
  unsafe fn(dst: *mut u16, stride: usize, level: usize, bd: usize);
type SseU8Fn = unsafe fn(
  rec: *const u8,
  rec_stride: usize,
  src: *const u8,
  src_stride: usize,
  tally: &mut [i64; MAX_LOOP_FILTER + 2],
  horizontal_p: bool,
  bd: usize,
);
type SseU16Fn = unsafe fn(
  rec: *const u16,
  rec_stride: usize,
  src: *const u16,
  src_stride: usize,
  tally: &mut [i64; MAX_LOOP_FILTER + 2],
  horizontal_p: bool,
  bd: usize,
);

#[cfg(feature = "check_asm")]
fn check_deblock_parity<T: Pixel>(
  rec: &PlaneRegionMut<'_, T>, ref_plane: &crate::frame::Plane<T>,
  width: usize, height: usize, name: &str,
) {
  let ref_reg = ref_plane.as_region();
  for y in 0..height {
    assert_eq!(
      &rec[y][..width],
      &ref_reg[y][..width],
      "{name} mismatch at row {y}"
    );
  }
}

macro_rules! define_deblock_dispatch {
  ($fn_name:ident, $u8_tbl:ident, $u16_tbl:ident, $w:expr, $h:expr) => {
    #[inline]
    pub fn $fn_name<T: Pixel>(
      rec: &mut PlaneRegionMut<'_, T>, level: usize, bd: usize,
      cpu: CpuFeatureLevel,
    ) {
      let call_rust = |dst: &mut PlaneRegionMut<'_, T>| {
        rust::$fn_name(dst, level, bd, cpu);
      };

      #[cfg(feature = "check_asm")]
      let ref_dst = {
        let mut copy = rec.scratch_copy();
        call_rust(&mut copy.as_region_mut());
        copy
      };

      debug_assert!(rec.rect().width >= $w && rec.rect().height >= $h);
      match T::type_enum() {
        PixelType::U8 => {
          if let Some(func) = $u8_tbl[cpu.as_index()] {
            // SAFETY: caller ensures subregion is at least ($w x $h) and
            // `cpu` matches detected target features.
            unsafe {
              func(
                rec.data_ptr_mut() as *mut u8,
                rec.plane_cfg.stride,
                level,
                bd,
              );
            }
          } else {
            call_rust(rec);
          }
        }
        PixelType::U16 => {
          if let Some(func) = $u16_tbl[cpu.as_index()] {
            // SAFETY: caller ensures subregion is at least ($w x $h) and
            // `cpu` matches detected target features.
            unsafe {
              func(
                rec.data_ptr_mut() as *mut u16,
                rec.plane_cfg.stride,
                level,
                bd,
              );
            }
          } else {
            call_rust(rec);
          }
        }
      }

      #[cfg(feature = "check_asm")]
      check_deblock_parity(rec, &ref_dst, $w, $h, stringify!($fn_name));
    }
  };
}

macro_rules! define_sse_dispatch {
  ($fn_name:ident, $u8_tbl:ident, $u16_tbl:ident, $taps:expr) => {
    #[inline]
    pub fn $fn_name<T: Pixel>(
      rec: &PlaneRegion<'_, T>, src: &PlaneRegion<'_, T>,
      tally: &mut [i64; MAX_LOOP_FILTER + 2], horizontal_p: bool, bd: usize,
      cpu: CpuFeatureLevel,
    ) {
      let call_rust = |t: &mut [i64; MAX_LOOP_FILTER + 2]| {
        rust::$fn_name(rec, src, t, horizontal_p, bd, cpu);
      };

      #[cfg(feature = "check_asm")]
      let ref_tally = {
        let mut copy = *tally;
        call_rust(&mut copy);
        copy
      };

      if horizontal_p {
        debug_assert!(rec.rect().width >= 4 && rec.rect().height >= $taps);
        debug_assert!(src.rect().width >= 4 && src.rect().height >= $taps);
      } else {
        debug_assert!(rec.rect().width >= $taps && rec.rect().height >= 4);
        debug_assert!(src.rect().width >= $taps && src.rect().height >= 4);
      }

      match T::type_enum() {
        PixelType::U8 => {
          if let Some(func) = $u8_tbl[cpu.as_index()] {
            // SAFETY: caller ensures regions cover the filter footprint and
            // `cpu` matches detected target features.
            unsafe {
              func(
                rec.data_ptr() as *const u8,
                rec.plane_cfg.stride,
                src.data_ptr() as *const u8,
                src.plane_cfg.stride,
                tally,
                horizontal_p,
                bd,
              );
            }
          } else {
            call_rust(tally);
          }
        }
        PixelType::U16 => {
          if let Some(func) = $u16_tbl[cpu.as_index()] {
            // SAFETY: caller ensures regions cover the filter footprint and
            // `cpu` matches detected target features.
            unsafe {
              func(
                rec.data_ptr() as *const u16,
                rec.plane_cfg.stride,
                src.data_ptr() as *const u16,
                src.plane_cfg.stride,
                tally,
                horizontal_p,
                bd,
              );
            }
          } else {
            call_rust(tally);
          }
        }
      }

      #[cfg(feature = "check_asm")]
      assert_eq!(*tally, ref_tally, "{} tally mismatch", stringify!($fn_name));
    }
  };
}

define_deblock_dispatch!(
  deblock_v_size4,
  DEBLOCK_V_SIZE4_U8_FNS,
  DEBLOCK_V_SIZE4_U16_FNS,
  4,
  4
);
define_deblock_dispatch!(
  deblock_v_size6,
  DEBLOCK_V_SIZE6_U8_FNS,
  DEBLOCK_V_SIZE6_U16_FNS,
  6,
  4
);
define_deblock_dispatch!(
  deblock_v_size8,
  DEBLOCK_V_SIZE8_U8_FNS,
  DEBLOCK_V_SIZE8_U16_FNS,
  8,
  4
);
define_deblock_dispatch!(
  deblock_v_size14,
  DEBLOCK_V_SIZE14_U8_FNS,
  DEBLOCK_V_SIZE14_U16_FNS,
  14,
  4
);
define_deblock_dispatch!(
  deblock_h_size4,
  DEBLOCK_H_SIZE4_U8_FNS,
  DEBLOCK_H_SIZE4_U16_FNS,
  4,
  4
);
define_deblock_dispatch!(
  deblock_h_size6,
  DEBLOCK_H_SIZE6_U8_FNS,
  DEBLOCK_H_SIZE6_U16_FNS,
  4,
  6
);
define_deblock_dispatch!(
  deblock_h_size8,
  DEBLOCK_H_SIZE8_U8_FNS,
  DEBLOCK_H_SIZE8_U16_FNS,
  4,
  8
);
define_deblock_dispatch!(
  deblock_h_size14,
  DEBLOCK_H_SIZE14_U8_FNS,
  DEBLOCK_H_SIZE14_U16_FNS,
  4,
  14
);

define_sse_dispatch!(sse_size4, SSE_SIZE4_U8_FNS, SSE_SIZE4_U16_FNS, 4);
define_sse_dispatch!(sse_size6, SSE_SIZE6_U8_FNS, SSE_SIZE6_U16_FNS, 6);
define_sse_dispatch!(sse_size8, SSE_SIZE8_U8_FNS, SSE_SIZE8_U16_FNS, 8);
define_sse_dispatch!(sse_size14, SSE_SIZE14_U8_FNS, SSE_SIZE14_U16_FNS, 14);

cpu_function_lookup_table!(
  DEBLOCK_V_SIZE4_U8_FNS: [Option<DeblockU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_v_size4_u8)),
    (AVX2, Some(impl_avx2::deblock_v_size4_u8))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_V_SIZE4_U16_FNS: [Option<DeblockU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_v_size4_u16)),
    (AVX2, Some(impl_avx2::deblock_v_size4_u16))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_V_SIZE6_U8_FNS: [Option<DeblockU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_v_size6_u8)),
    (AVX2, Some(impl_avx2::deblock_v_size6_u8))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_V_SIZE6_U16_FNS: [Option<DeblockU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_v_size6_u16)),
    (AVX2, Some(impl_avx2::deblock_v_size6_u16))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_V_SIZE8_U8_FNS: [Option<DeblockU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_v_size8_u8)),
    (AVX2, Some(impl_avx2::deblock_v_size8_u8))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_V_SIZE8_U16_FNS: [Option<DeblockU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_v_size8_u16)),
    (AVX2, Some(impl_avx2::deblock_v_size8_u16))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_V_SIZE14_U8_FNS: [Option<DeblockU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_v_size14_u8)),
    (AVX2, Some(impl_avx2::deblock_v_size14_u8))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_V_SIZE14_U16_FNS: [Option<DeblockU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_v_size14_u16)),
    (AVX2, Some(impl_avx2::deblock_v_size14_u16))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_H_SIZE4_U8_FNS: [Option<DeblockU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_h_size4_u8)),
    (AVX2, Some(impl_avx2::deblock_h_size4_u8))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_H_SIZE4_U16_FNS: [Option<DeblockU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_h_size4_u16)),
    (AVX2, Some(impl_avx2::deblock_h_size4_u16))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_H_SIZE6_U8_FNS: [Option<DeblockU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_h_size6_u8)),
    (AVX2, Some(impl_avx2::deblock_h_size6_u8))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_H_SIZE6_U16_FNS: [Option<DeblockU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_h_size6_u16)),
    (AVX2, Some(impl_avx2::deblock_h_size6_u16))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_H_SIZE8_U8_FNS: [Option<DeblockU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_h_size8_u8)),
    (AVX2, Some(impl_avx2::deblock_h_size8_u8))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_H_SIZE8_U16_FNS: [Option<DeblockU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_h_size8_u16)),
    (AVX2, Some(impl_avx2::deblock_h_size8_u16))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_H_SIZE14_U8_FNS: [Option<DeblockU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_h_size14_u8)),
    (AVX2, Some(impl_avx2::deblock_h_size14_u8))
  ]
);
cpu_function_lookup_table!(
  DEBLOCK_H_SIZE14_U16_FNS: [Option<DeblockU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::deblock_h_size14_u16)),
    (AVX2, Some(impl_avx2::deblock_h_size14_u16))
  ]
);
cpu_function_lookup_table!(
  SSE_SIZE4_U8_FNS: [Option<SseU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::sse_size4_u8)),
    (AVX2, Some(impl_avx2::sse_size4_u8))
  ]
);
cpu_function_lookup_table!(
  SSE_SIZE4_U16_FNS: [Option<SseU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::sse_size4_u16)),
    (AVX2, Some(impl_avx2::sse_size4_u16))
  ]
);
cpu_function_lookup_table!(
  SSE_SIZE6_U8_FNS: [Option<SseU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::sse_size6_u8)),
    (AVX2, Some(impl_avx2::sse_size6_u8))
  ]
);
cpu_function_lookup_table!(
  SSE_SIZE6_U16_FNS: [Option<SseU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::sse_size6_u16)),
    (AVX2, Some(impl_avx2::sse_size6_u16))
  ]
);
cpu_function_lookup_table!(
  SSE_SIZE8_U8_FNS: [Option<SseU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::sse_size8_u8)),
    (AVX2, Some(impl_avx2::sse_size8_u8))
  ]
);
cpu_function_lookup_table!(
  SSE_SIZE8_U16_FNS: [Option<SseU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::sse_size8_u16)),
    (AVX2, Some(impl_avx2::sse_size8_u16))
  ]
);
cpu_function_lookup_table!(
  SSE_SIZE14_U8_FNS: [Option<SseU8Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::sse_size14_u8)),
    (AVX2, Some(impl_avx2::sse_size14_u8))
  ]
);
cpu_function_lookup_table!(
  SSE_SIZE14_U16_FNS: [Option<SseU16Fn>],
  default: None,
  [
    (SSE2, Some(impl_sse2::sse_size14_u16)),
    (AVX2, Some(impl_avx2::sse_size14_u16))
  ]
);

macro_rules! define_deblock_isa {
  ($mod_name:ident, $feat:literal, $abs_mode:ident, $sel_mode:ident) => {
    mod $mod_name {
      use super::*;

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn abs_diff_i16(a: __m128i, b: __m128i) -> __m128i {
        define_deblock_isa!(@abs $abs_mode, a, b)
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn select_i16(m: __m128i, t: __m128i, f: __m128i) -> __m128i {
        define_deblock_isa!(@sel $sel_mode, m, t, f)
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn clamp_i16(x: __m128i, lo: __m128i, hi: __m128i) -> __m128i {
        _mm_min_epi16(_mm_max_epi16(x, lo), hi)
      }

      // ---- Load / store helpers (strictly in-bounds, zero OOB reads) ----

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn load_row4_u8(p: *const u8, zero: __m128i) -> __m128i {
        let w = ptr::read_unaligned(p as *const u32) as i32;
        _mm_unpacklo_epi8(_mm_cvtsi32_si128(w), zero)
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn load_row8_u8(p: *const u8, zero: __m128i) -> __m128i {
        _mm_unpacklo_epi8(_mm_loadl_epi64(p as *const __m128i), zero)
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn load_row4_u16(p: *const u16) -> __m128i {
        _mm_loadl_epi64(p as *const __m128i)
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn load_row8_u16(p: *const u16) -> __m128i {
        _mm_loadu_si128(p as *const __m128i)
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn store_row4_u8(p: *mut u8, v: __m128i) {
        let packed = _mm_packus_epi16(v, v);
        ptr::write_unaligned(p as *mut u32, _mm_cvtsi128_si32(packed) as u32);
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn store_row4_u16(p: *mut u16, v: __m128i) {
        _mm_storel_epi64(p as *mut __m128i, v);
      }

      // Transpose 4 rows of 4 i16s (low 64 bits each) -> 4 cols (low 64 bits)
      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn transpose_4x4(
        r0: __m128i, r1: __m128i, r2: __m128i, r3: __m128i,
      ) -> (__m128i, __m128i, __m128i, __m128i) {
        let t0 = _mm_unpacklo_epi16(r0, r1);
        let t1 = _mm_unpacklo_epi16(r2, r3);
        let c01 = _mm_unpacklo_epi32(t0, t1);
        let c23 = _mm_unpackhi_epi32(t0, t1);
        (c01, _mm_srli_si128::<8>(c01), c23, _mm_srli_si128::<8>(c23))
      }

      // Transpose 4 rows of 8 i16s -> 8 cols (low 64 bits each)
      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn transpose_8x4(
        r0: __m128i, r1: __m128i, r2: __m128i, r3: __m128i,
      ) -> (
        __m128i,
        __m128i,
        __m128i,
        __m128i,
        __m128i,
        __m128i,
        __m128i,
        __m128i,
      ) {
        let t0 = _mm_unpacklo_epi16(r0, r1);
        let t1 = _mm_unpacklo_epi16(r2, r3);
        let t2 = _mm_unpackhi_epi16(r0, r1);
        let t3 = _mm_unpackhi_epi16(r2, r3);
        let c01 = _mm_unpacklo_epi32(t0, t1);
        let c23 = _mm_unpackhi_epi32(t0, t1);
        let c45 = _mm_unpacklo_epi32(t2, t3);
        let c67 = _mm_unpackhi_epi32(t2, t3);
        (
          c01,
          _mm_srli_si128::<8>(c01),
          c23,
          _mm_srli_si128::<8>(c23),
          c45,
          _mm_srli_si128::<8>(c45),
          c67,
          _mm_srli_si128::<8>(c67),
        )
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn store_4x4_t_u8(
        dst: *mut u8, stride: usize, c0: __m128i, c1: __m128i, c2: __m128i,
        c3: __m128i,
      ) {
        let u01 = _mm_unpacklo_epi16(c0, c1);
        let u23 = _mm_unpacklo_epi16(c2, c3);
        let p = _mm_packus_epi16(u01, u23);
        let rows = _mm_unpacklo_epi16(p, _mm_srli_si128::<8>(p));
        let r01 = _mm_cvtsi128_si64(rows) as u64;
        let r23 = _mm_cvtsi128_si64(_mm_srli_si128::<8>(rows)) as u64;
        ptr::write_unaligned(dst as *mut u32, r01 as u32);
        ptr::write_unaligned(dst.add(stride) as *mut u32, (r01 >> 32) as u32);
        ptr::write_unaligned(dst.add(stride * 2) as *mut u32, r23 as u32);
        ptr::write_unaligned(
          dst.add(stride * 3) as *mut u32,
          (r23 >> 32) as u32,
        );
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn store_2x4_t_u8(
        dst: *mut u8, stride: usize, c0: __m128i, c1: __m128i,
      ) {
        let u01 = _mm_unpacklo_epi16(c0, c1);
        let p = _mm_packus_epi16(u01, u01);
        let v = _mm_cvtsi128_si64(p) as u64;
        ptr::write_unaligned(dst as *mut u16, v as u16);
        ptr::write_unaligned(dst.add(stride) as *mut u16, (v >> 16) as u16);
        ptr::write_unaligned(
          dst.add(stride * 2) as *mut u16,
          (v >> 32) as u16,
        );
        ptr::write_unaligned(
          dst.add(stride * 3) as *mut u16,
          (v >> 48) as u16,
        );
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn store_4x4_t_u16(
        dst: *mut u16, stride: usize, c0: __m128i, c1: __m128i, c2: __m128i,
        c3: __m128i,
      ) {
        let t0 = _mm_unpacklo_epi16(c0, c1);
        let t1 = _mm_unpacklo_epi16(c2, c3);
        let r01 = _mm_unpacklo_epi32(t0, t1);
        let r23 = _mm_unpackhi_epi32(t0, t1);
        _mm_storel_epi64(dst as *mut __m128i, r01);
        _mm_storel_epi64(
          dst.add(stride) as *mut __m128i,
          _mm_srli_si128::<8>(r01),
        );
        _mm_storel_epi64(dst.add(stride * 2) as *mut __m128i, r23);
        _mm_storel_epi64(
          dst.add(stride * 3) as *mut __m128i,
          _mm_srli_si128::<8>(r23),
        );
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn store_2x4_t_u16(
        dst: *mut u16, stride: usize, c0: __m128i, c1: __m128i,
      ) {
        let u01 = _mm_unpacklo_epi16(c0, c1);
        let lo = _mm_cvtsi128_si64(u01) as u64;
        let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(u01)) as u64;
        ptr::write_unaligned(dst as *mut u32, lo as u32);
        ptr::write_unaligned(dst.add(stride) as *mut u32, (lo >> 32) as u32);
        ptr::write_unaligned(dst.add(stride * 2) as *mut u32, hi as u32);
        ptr::write_unaligned(
          dst.add(stride * 3) as *mut u32,
          (hi >> 32) as u32,
        );
      }

      // ---- Core 4-line SIMD filters (exact for all bd in {8, 10, 12}) ----

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn narrow2_4(
        p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, shift: usize,
      ) -> (__m128i, __m128i) {
        let lim = 128i16 << shift;
        let slo = _mm_set1_epi16(-lim);
        let shi = _mm_set1_epi16(lim - 1);
        let phi = _mm_set1_epi16(((256i32 << shift) - 1) as i16);
        let zero = _mm_setzero_si128();

        let f0 = clamp_i16(_mm_sub_epi16(p1, q1), slo, shi);
        let dq = _mm_sub_epi16(q0, p0);
        let d3 = _mm_add_epi16(_mm_add_epi16(dq, dq), dq);
        let sum = _mm_add_epi16(f0, d3);
        let f1 = _mm_srai_epi16(
          clamp_i16(_mm_add_epi16(sum, _mm_set1_epi16(4)), slo, shi),
          3,
        );
        let f2 = _mm_srai_epi16(
          clamp_i16(_mm_add_epi16(sum, _mm_set1_epi16(3)), slo, shi),
          3,
        );
        (
          clamp_i16(_mm_add_epi16(p0, f2), zero, phi),
          clamp_i16(_mm_sub_epi16(q0, f1), zero, phi),
        )
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn narrow4_4(
        p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, shift: usize,
      ) -> (__m128i, __m128i, __m128i, __m128i) {
        let lim = 128i16 << shift;
        let slo = _mm_set1_epi16(-lim);
        let shi = _mm_set1_epi16(lim - 1);
        let phi = _mm_set1_epi16(((256i32 << shift) - 1) as i16);
        let zero = _mm_setzero_si128();

        let dq = _mm_sub_epi16(q0, p0);
        let d3 = _mm_add_epi16(_mm_add_epi16(dq, dq), dq);
        let f1 = _mm_srai_epi16(
          clamp_i16(_mm_add_epi16(d3, _mm_set1_epi16(4)), slo, shi),
          3,
        );
        let f2 = _mm_srai_epi16(
          clamp_i16(_mm_add_epi16(d3, _mm_set1_epi16(3)), slo, shi),
          3,
        );
        let f3 = _mm_srai_epi16(_mm_add_epi16(f1, _mm_set1_epi16(1)), 1);
        (
          clamp_i16(_mm_add_epi16(p1, f3), zero, phi),
          clamp_i16(_mm_add_epi16(p0, f2), zero, phi),
          clamp_i16(_mm_sub_epi16(q0, f1), zero, phi),
          clamp_i16(_mm_sub_epi16(q1, f3), zero, phi),
        )
      }

      // Telescoping wide6: all intermediates in [4, 32764] even at 12-bit.
      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn wide6_4(
        p2: __m128i, p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i,
        q2: __m128i,
      ) -> (__m128i, __m128i, __m128i, __m128i) {
        let p2x2 = _mm_add_epi16(p2, p2);
        let p1x2 = _mm_add_epi16(p1, p1);
        let p0x2 = _mm_add_epi16(p0, p0);
        let s0 = _mm_add_epi16(
          _mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(p2x2, p2), p1x2),
            _mm_add_epi16(p0x2, q0),
          ),
          _mm_set1_epi16(4),
        );
        let s1 = _mm_add_epi16(_mm_add_epi16(_mm_sub_epi16(s0, p2x2), q0), q1);
        let s2 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s1, p2), p1), q1),
          q2,
        );
        let s3 = _mm_add_epi16(
          _mm_sub_epi16(_mm_sub_epi16(s2, p1), p0),
          _mm_add_epi16(q2, q2),
        );
        (
          _mm_srli_epi16(s0, 3),
          _mm_srli_epi16(s1, 3),
          _mm_srli_epi16(s2, 3),
          _mm_srli_epi16(s3, 3),
        )
      }

      // Telescoping wide8: all intermediates in [4, 32764] even at 12-bit.
      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn wide8_6(
        p3: __m128i, p2: __m128i, p1: __m128i, p0: __m128i, q0: __m128i,
        q1: __m128i, q2: __m128i, q3: __m128i,
      ) -> (__m128i, __m128i, __m128i, __m128i, __m128i, __m128i) {
        let p3x3 = _mm_add_epi16(_mm_add_epi16(p3, p3), p3);
        let p2x2 = _mm_add_epi16(p2, p2);
        let s0 = _mm_add_epi16(
          _mm_add_epi16(
            _mm_add_epi16(p3x3, p2x2),
            _mm_add_epi16(_mm_add_epi16(p1, p0), q0),
          ),
          _mm_set1_epi16(4),
        );
        let s1 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s0, p3), p2), p1),
          q1,
        );
        let s2 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s1, p3), p1), p0),
          q2,
        );
        let s3 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s2, p3), p0), q0),
          q3,
        );
        let s4 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s3, p2), q0), q1),
          q3,
        );
        let s5 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s4, p1), q1), q2),
          q3,
        );
        (
          _mm_srli_epi16(s0, 3),
          _mm_srli_epi16(s1, 3),
          _mm_srli_epi16(s2, 3),
          _mm_srli_epi16(s3, 3),
          _mm_srli_epi16(s4, 3),
          _mm_srli_epi16(s5, 3),
        )
      }

      // Telescoping wide14 in unsigned u16: subtracting before adding keeps
      // every intermediate strictly within [8, 65528] <= 65535 even at 12-bit.
      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn wide14_12(
        p6: __m128i, p5: __m128i, p4: __m128i, p3: __m128i, p2: __m128i,
        p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, q2: __m128i,
        q3: __m128i, q4: __m128i, q5: __m128i, q6: __m128i,
      ) -> [__m128i; 12] {
        let p6x2 = _mm_add_epi16(p6, p6);
        let p6x7 = _mm_sub_epi16(_mm_slli_epi16(p6, 3), p6);
        let s0 = _mm_add_epi16(
          _mm_add_epi16(
            _mm_add_epi16(p6x7, _mm_add_epi16(p5, p5)),
            _mm_add_epi16(_mm_add_epi16(p4, p4), p3),
          ),
          _mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(p2, p1), _mm_add_epi16(p0, q0)),
            _mm_set1_epi16(8),
          ),
        );
        let s1 = _mm_add_epi16(_mm_add_epi16(_mm_sub_epi16(s0, p6x2), p3), q1);
        let s2 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s1, p6), p5), p2),
          q2,
        );
        let s3 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s2, p6), p4), p1),
          q3,
        );
        let s4 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s3, p6), p3), p0),
          q4,
        );
        let s5 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s4, p6), p2), q0),
          q5,
        );
        let s6 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s5, p6), p1), q1),
          q6,
        );
        let s7 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s6, p5), p0), q2),
          q6,
        );
        let s8 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s7, p4), q0), q3),
          q6,
        );
        let s9 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s8, p3), q1), q4),
          q6,
        );
        let s10 = _mm_add_epi16(
          _mm_add_epi16(_mm_sub_epi16(_mm_sub_epi16(s9, p2), q2), q5),
          q6,
        );
        let s11 = _mm_add_epi16(
          _mm_sub_epi16(_mm_sub_epi16(s10, p1), q3),
          _mm_add_epi16(q6, q6),
        );
        [
          _mm_srli_epi16(s0, 4),
          _mm_srli_epi16(s1, 4),
          _mm_srli_epi16(s2, 4),
          _mm_srli_epi16(s3, 4),
          _mm_srli_epi16(s4, 4),
          _mm_srli_epi16(s5, 4),
          _mm_srli_epi16(s6, 4),
          _mm_srli_epi16(s7, 4),
          _mm_srli_epi16(s8, 4),
          _mm_srli_epi16(s9, 4),
          _mm_srli_epi16(s10, 4),
          _mm_srli_epi16(s11, 4),
        ]
      }

      // ---- Core 4-line deblock filters (early exit + branch gating) ----

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn filter_size4_core(
        p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, level: usize,
        shift: usize,
      ) -> Option<(__m128i, __m128i, __m128i, __m128i)> {
        let lim = _mm_set1_epi16((level << shift) as i16);
        let blim = _mm_set1_epi16(((3 * level + 4) << shift) as i16);
        let thr = _mm_set1_epi16(((level >> 4) << shift) as i16);

        let d10 = abs_diff_i16(p1, p0);
        let dq10 = abs_diff_i16(q1, q0);
        let inner = _mm_max_epi16(d10, dq10);
        let d0 = abs_diff_i16(p0, q0);
        let d1 = abs_diff_i16(p1, q1);
        let bl = _mm_add_epi16(_mm_add_epi16(d0, d0), _mm_srli_epi16(d1, 1));

        let fail =
          _mm_or_si128(_mm_cmpgt_epi16(inner, lim), _mm_cmpgt_epi16(bl, blim));
        let fail_bits = _mm_movemask_epi8(fail) & 0xFF;
        if fail_bits == 0xFF {
          return None;
        }
        let active_bits = (!fail_bits) & 0xFF;
        let all_ones = _mm_cmpeq_epi16(lim, lim);
        let pass = _mm_andnot_si128(fail, all_ones);
        let nhev = _mm_andnot_si128(_mm_cmpgt_epi16(inner, thr), all_ones);
        let nhev_bits = _mm_movemask_epi8(nhev) & 0xFF;

        let (o0, o1, o2, o3) = if (nhev_bits & active_bits) == active_bits {
          narrow4_4(p1, p0, q0, q1, shift)
        } else if (nhev_bits & active_bits) == 0 {
          let (n2_p0, n2_q0) = narrow2_4(p1, p0, q0, q1, shift);
          (p1, n2_p0, n2_q0, q1)
        } else {
          let (n2_p0, n2_q0) = narrow2_4(p1, p0, q0, q1, shift);
          let (n4_p1, n4_p0, n4_q0, n4_q1) = narrow4_4(p1, p0, q0, q1, shift);
          (
            select_i16(nhev, n4_p1, p1),
            select_i16(nhev, n4_p0, n2_p0),
            select_i16(nhev, n4_q0, n2_q0),
            select_i16(nhev, n4_q1, q1),
          )
        };

        if fail_bits == 0 {
          Some((o0, o1, o2, o3))
        } else {
          Some((
            select_i16(pass, o0, p1),
            select_i16(pass, o1, p0),
            select_i16(pass, o2, q0),
            select_i16(pass, o3, q1),
          ))
        }
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn filter_size6_core(
        p2: __m128i, p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i,
        q2: __m128i, level: usize, shift: usize,
      ) -> Option<(__m128i, __m128i, __m128i, __m128i)> {
        let lim = _mm_set1_epi16((level << shift) as i16);
        let blim = _mm_set1_epi16(((3 * level + 4) << shift) as i16);
        let thr = _mm_set1_epi16(((level >> 4) << shift) as i16);
        let flat = _mm_set1_epi16(1i16 << shift);

        let d21 = abs_diff_i16(p2, p1);
        let d10 = abs_diff_i16(p1, p0);
        let dq21 = abs_diff_i16(q2, q1);
        let dq10 = abs_diff_i16(q1, q0);
        let inner = _mm_max_epi16(d10, dq10);
        let adj = _mm_max_epi16(inner, _mm_max_epi16(d21, dq21));
        let d0 = abs_diff_i16(p0, q0);
        let d1 = abs_diff_i16(p1, q1);
        let bl = _mm_add_epi16(_mm_add_epi16(d0, d0), _mm_srli_epi16(d1, 1));

        let fail =
          _mm_or_si128(_mm_cmpgt_epi16(adj, lim), _mm_cmpgt_epi16(bl, blim));
        let fail_bits = _mm_movemask_epi8(fail) & 0xFF;
        if fail_bits == 0xFF {
          return None;
        }
        let active_bits = (!fail_bits) & 0xFF;
        let all_ones = _mm_cmpeq_epi16(lim, lim);
        let pass = _mm_andnot_si128(fail, all_ones);

        let f6_max = _mm_max_epi16(
          inner,
          _mm_max_epi16(abs_diff_i16(p2, p0), abs_diff_i16(q2, q0)),
        );
        let fm = _mm_andnot_si128(_mm_cmpgt_epi16(f6_max, flat), all_ones);
        let flat_bits = _mm_movemask_epi8(fm) & 0xFF;
        let flat_active = flat_bits & active_bits;
        let nf_active = (!flat_bits) & active_bits;

        let (o0, o1, o2, o3) = if nf_active == 0 {
          wide6_4(p2, p1, p0, q0, q1, q2)
        } else {
          let nhev = _mm_andnot_si128(_mm_cmpgt_epi16(inner, thr), all_ones);
          let nhev_bits = _mm_movemask_epi8(nhev) & 0xFF;
          let (no0, no1, no2, no3) = if (nhev_bits & nf_active) == nf_active {
            narrow4_4(p1, p0, q0, q1, shift)
          } else if (nhev_bits & nf_active) == 0 {
            let (n2_p0, n2_q0) = narrow2_4(p1, p0, q0, q1, shift);
            (p1, n2_p0, n2_q0, q1)
          } else {
            let (n2_p0, n2_q0) = narrow2_4(p1, p0, q0, q1, shift);
            let (n4_p1, n4_p0, n4_q0, n4_q1) =
              narrow4_4(p1, p0, q0, q1, shift);
            (
              select_i16(nhev, n4_p1, p1),
              select_i16(nhev, n4_p0, n2_p0),
              select_i16(nhev, n4_q0, n2_q0),
              select_i16(nhev, n4_q1, q1),
            )
          };
          if flat_active == 0 {
            (no0, no1, no2, no3)
          } else {
            let (w0, w1, w2, w3) = wide6_4(p2, p1, p0, q0, q1, q2);
            (
              select_i16(fm, w0, no0),
              select_i16(fm, w1, no1),
              select_i16(fm, w2, no2),
              select_i16(fm, w3, no3),
            )
          }
        };

        if fail_bits == 0 {
          Some((o0, o1, o2, o3))
        } else {
          Some((
            select_i16(pass, o0, p1),
            select_i16(pass, o1, p0),
            select_i16(pass, o2, q0),
            select_i16(pass, o3, q1),
          ))
        }
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn filter_size8_core(
        p3: __m128i, p2: __m128i, p1: __m128i, p0: __m128i, q0: __m128i,
        q1: __m128i, q2: __m128i, q3: __m128i, level: usize, shift: usize,
      ) -> Option<(__m128i, __m128i, __m128i, __m128i, __m128i, __m128i)> {
        let lim = _mm_set1_epi16((level << shift) as i16);
        let blim = _mm_set1_epi16(((3 * level + 4) << shift) as i16);
        let thr = _mm_set1_epi16(((level >> 4) << shift) as i16);
        let flat = _mm_set1_epi16(1i16 << shift);

        let d32 = abs_diff_i16(p3, p2);
        let d21 = abs_diff_i16(p2, p1);
        let d10 = abs_diff_i16(p1, p0);
        let dq32 = abs_diff_i16(q3, q2);
        let dq21 = abs_diff_i16(q2, q1);
        let dq10 = abs_diff_i16(q1, q0);
        let inner = _mm_max_epi16(d10, dq10);
        let adj = _mm_max_epi16(
          inner,
          _mm_max_epi16(_mm_max_epi16(d32, d21), _mm_max_epi16(dq32, dq21)),
        );
        let d0 = abs_diff_i16(p0, q0);
        let d1 = abs_diff_i16(p1, q1);
        let bl = _mm_add_epi16(_mm_add_epi16(d0, d0), _mm_srli_epi16(d1, 1));

        let fail =
          _mm_or_si128(_mm_cmpgt_epi16(adj, lim), _mm_cmpgt_epi16(bl, blim));
        let fail_bits = _mm_movemask_epi8(fail) & 0xFF;
        if fail_bits == 0xFF {
          return None;
        }
        let active_bits = (!fail_bits) & 0xFF;
        let all_ones = _mm_cmpeq_epi16(lim, lim);
        let pass = _mm_andnot_si128(fail, all_ones);

        let f8_max = _mm_max_epi16(
          inner,
          _mm_max_epi16(
            _mm_max_epi16(abs_diff_i16(p2, p0), abs_diff_i16(q2, q0)),
            _mm_max_epi16(abs_diff_i16(p3, p0), abs_diff_i16(q3, q0)),
          ),
        );
        let fm = _mm_andnot_si128(_mm_cmpgt_epi16(f8_max, flat), all_ones);
        let flat_bits = _mm_movemask_epi8(fm) & 0xFF;
        let flat_active = flat_bits & active_bits;
        let nf_active = (!flat_bits) & active_bits;

        let (o0, o1, o2, o3, o4, o5) = if nf_active == 0 {
          wide8_6(p3, p2, p1, p0, q0, q1, q2, q3)
        } else {
          let nhev = _mm_andnot_si128(_mm_cmpgt_epi16(inner, thr), all_ones);
          let nhev_bits = _mm_movemask_epi8(nhev) & 0xFF;
          let (no1, no2, no3, no4) = if (nhev_bits & nf_active) == nf_active {
            narrow4_4(p1, p0, q0, q1, shift)
          } else if (nhev_bits & nf_active) == 0 {
            let (n2_p0, n2_q0) = narrow2_4(p1, p0, q0, q1, shift);
            (p1, n2_p0, n2_q0, q1)
          } else {
            let (n2_p0, n2_q0) = narrow2_4(p1, p0, q0, q1, shift);
            let (n4_p1, n4_p0, n4_q0, n4_q1) =
              narrow4_4(p1, p0, q0, q1, shift);
            (
              select_i16(nhev, n4_p1, p1),
              select_i16(nhev, n4_p0, n2_p0),
              select_i16(nhev, n4_q0, n2_q0),
              select_i16(nhev, n4_q1, q1),
            )
          };
          if flat_active == 0 {
            (p2, no1, no2, no3, no4, q2)
          } else {
            let (w0, w1, w2, w3, w4, w5) =
              wide8_6(p3, p2, p1, p0, q0, q1, q2, q3);
            (
              select_i16(fm, w0, p2),
              select_i16(fm, w1, no1),
              select_i16(fm, w2, no2),
              select_i16(fm, w3, no3),
              select_i16(fm, w4, no4),
              select_i16(fm, w5, q2),
            )
          }
        };

        if fail_bits == 0 {
          Some((o0, o1, o2, o3, o4, o5))
        } else {
          Some((
            select_i16(pass, o0, p2),
            select_i16(pass, o1, p1),
            select_i16(pass, o2, p0),
            select_i16(pass, o3, q0),
            select_i16(pass, o4, q1),
            select_i16(pass, o5, q2),
          ))
        }
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn filter_size14_core(
        p6: __m128i, p5: __m128i, p4: __m128i, p3: __m128i, p2: __m128i,
        p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, q2: __m128i,
        q3: __m128i, q4: __m128i, q5: __m128i, q6: __m128i, level: usize,
        shift: usize,
      ) -> Option<[__m128i; 12]> {
        let lim = _mm_set1_epi16((level << shift) as i16);
        let blim = _mm_set1_epi16(((3 * level + 4) << shift) as i16);
        let thr = _mm_set1_epi16(((level >> 4) << shift) as i16);
        let flat = _mm_set1_epi16(1i16 << shift);

        let d32 = abs_diff_i16(p3, p2);
        let d21 = abs_diff_i16(p2, p1);
        let d10 = abs_diff_i16(p1, p0);
        let dq32 = abs_diff_i16(q3, q2);
        let dq21 = abs_diff_i16(q2, q1);
        let dq10 = abs_diff_i16(q1, q0);
        let inner = _mm_max_epi16(d10, dq10);
        let adj = _mm_max_epi16(
          inner,
          _mm_max_epi16(_mm_max_epi16(d32, d21), _mm_max_epi16(dq32, dq21)),
        );
        let d0 = abs_diff_i16(p0, q0);
        let d1 = abs_diff_i16(p1, q1);
        let bl = _mm_add_epi16(_mm_add_epi16(d0, d0), _mm_srli_epi16(d1, 1));

        let fail =
          _mm_or_si128(_mm_cmpgt_epi16(adj, lim), _mm_cmpgt_epi16(bl, blim));
        let fail_bits = _mm_movemask_epi8(fail) & 0xFF;
        if fail_bits == 0xFF {
          return None;
        }
        let active_bits = (!fail_bits) & 0xFF;
        let all_ones = _mm_cmpeq_epi16(lim, lim);
        let pass = _mm_andnot_si128(fail, all_ones);

        let f8_max = _mm_max_epi16(
          inner,
          _mm_max_epi16(
            _mm_max_epi16(abs_diff_i16(p2, p0), abs_diff_i16(q2, q0)),
            _mm_max_epi16(abs_diff_i16(p3, p0), abs_diff_i16(q3, q0)),
          ),
        );
        let fm8 = _mm_andnot_si128(_mm_cmpgt_epi16(f8_max, flat), all_ones);
        let f8_bits = _mm_movemask_epi8(fm8) & 0xFF;
        let f8_active = f8_bits & active_bits;
        let nf_active = (!f8_bits) & active_bits;

        let mut out = [p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5];

        if nf_active != 0 {
          let nhev = _mm_andnot_si128(_mm_cmpgt_epi16(inner, thr), all_ones);
          let nhev_bits = _mm_movemask_epi8(nhev) & 0xFF;
          let (no1, no2, no3, no4) = if (nhev_bits & nf_active) == nf_active {
            narrow4_4(p1, p0, q0, q1, shift)
          } else if (nhev_bits & nf_active) == 0 {
            let (n2_p0, n2_q0) = narrow2_4(p1, p0, q0, q1, shift);
            (p1, n2_p0, n2_q0, q1)
          } else {
            let (n2_p0, n2_q0) = narrow2_4(p1, p0, q0, q1, shift);
            let (n4_p1, n4_p0, n4_q0, n4_q1) =
              narrow4_4(p1, p0, q0, q1, shift);
            (
              select_i16(nhev, n4_p1, p1),
              select_i16(nhev, n4_p0, n2_p0),
              select_i16(nhev, n4_q0, n2_q0),
              select_i16(nhev, n4_q1, q1),
            )
          };
          out[4] = no1;
          out[5] = no2;
          out[6] = no3;
          out[7] = no4;
        }

        if f8_active != 0 {
          let f14_max = _mm_max_epi16(
            _mm_max_epi16(abs_diff_i16(p4, p0), abs_diff_i16(q4, q0)),
            _mm_max_epi16(
              _mm_max_epi16(abs_diff_i16(p5, p0), abs_diff_i16(q5, q0)),
              _mm_max_epi16(abs_diff_i16(p6, p0), abs_diff_i16(q6, q0)),
            ),
          );
          let fm14 =
            _mm_andnot_si128(_mm_cmpgt_epi16(f14_max, flat), all_ones);
          let f14_bits = _mm_movemask_epi8(fm14) & 0xFF;
          let f14_active = f14_bits & f8_active;
          let w8_active = (!f14_bits) & f8_active;

          if f14_active == active_bits {
            out = wide14_12(
              p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6,
            );
          } else {
            if w8_active != 0 {
              let (w0, w1, w2, w3, w4, w5) =
                wide8_6(p3, p2, p1, p0, q0, q1, q2, q3);
              let m_w8 = _mm_andnot_si128(fm14, fm8);
              out[3] = select_i16(m_w8, w0, out[3]);
              out[4] = select_i16(m_w8, w1, out[4]);
              out[5] = select_i16(m_w8, w2, out[5]);
              out[6] = select_i16(m_w8, w3, out[6]);
              out[7] = select_i16(m_w8, w4, out[7]);
              out[8] = select_i16(m_w8, w5, out[8]);
            }
            if f14_active != 0 {
              let w14 = wide14_12(
                p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6,
              );
              let m_w14 = _mm_and_si128(fm8, fm14);
              for k in 0..12 {
                out[k] = select_i16(m_w14, w14[k], out[k]);
              }
            }
          }
        }

        if fail_bits != 0 {
          let orig = [p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5];
          for k in 0..12 {
            out[k] = select_i16(pass, out[k], orig[k]);
          }
        }
        Some(out)
      }

      // ---- Vertical & horizontal deblock entry points (u8 and u16) ----

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_v_size4_u8(
        dst: *mut u8, stride: usize, level: usize, bd: usize,
      ) {
        debug_assert_eq!(bd, 8);
        let zero = _mm_setzero_si128();
        let (p1, p0, q0, q1) = transpose_4x4(
          load_row4_u8(dst, zero),
          load_row4_u8(dst.add(stride), zero),
          load_row4_u8(dst.add(stride * 2), zero),
          load_row4_u8(dst.add(stride * 3), zero),
        );
        if let Some((o0, o1, o2, o3)) =
          filter_size4_core(p1, p0, q0, q1, level, 0)
        {
          store_4x4_t_u8(dst, stride, o0, o1, o2, o3);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_v_size4_u16(
        dst: *mut u16, stride: usize, level: usize, bd: usize,
      ) {
        let (p1, p0, q0, q1) = transpose_4x4(
          load_row4_u16(dst),
          load_row4_u16(dst.add(stride)),
          load_row4_u16(dst.add(stride * 2)),
          load_row4_u16(dst.add(stride * 3)),
        );
        if let Some((o0, o1, o2, o3)) =
          filter_size4_core(p1, p0, q0, q1, level, bd - 8)
        {
          store_4x4_t_u16(dst, stride, o0, o1, o2, o3);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_h_size4_u8(
        dst: *mut u8, stride: usize, level: usize, bd: usize,
      ) {
        debug_assert_eq!(bd, 8);
        let zero = _mm_setzero_si128();
        let p1 = load_row4_u8(dst, zero);
        let p0 = load_row4_u8(dst.add(stride), zero);
        let q0 = load_row4_u8(dst.add(stride * 2), zero);
        let q1 = load_row4_u8(dst.add(stride * 3), zero);
        if let Some((o0, o1, o2, o3)) =
          filter_size4_core(p1, p0, q0, q1, level, 0)
        {
          store_row4_u8(dst, o0);
          store_row4_u8(dst.add(stride), o1);
          store_row4_u8(dst.add(stride * 2), o2);
          store_row4_u8(dst.add(stride * 3), o3);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_h_size4_u16(
        dst: *mut u16, stride: usize, level: usize, bd: usize,
      ) {
        let p1 = load_row4_u16(dst);
        let p0 = load_row4_u16(dst.add(stride));
        let q0 = load_row4_u16(dst.add(stride * 2));
        let q1 = load_row4_u16(dst.add(stride * 3));
        if let Some((o0, o1, o2, o3)) =
          filter_size4_core(p1, p0, q0, q1, level, bd - 8)
        {
          store_row4_u16(dst, o0);
          store_row4_u16(dst.add(stride), o1);
          store_row4_u16(dst.add(stride * 2), o2);
          store_row4_u16(dst.add(stride * 3), o3);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_v_size6_u8(
        dst: *mut u8, stride: usize, level: usize, bd: usize,
      ) {
        debug_assert_eq!(bd, 8);
        let zero = _mm_setzero_si128();
        let (p2, p1, p0, q0) = transpose_4x4(
          load_row4_u8(dst, zero),
          load_row4_u8(dst.add(stride), zero),
          load_row4_u8(dst.add(stride * 2), zero),
          load_row4_u8(dst.add(stride * 3), zero),
        );
        let (_, _, q1, q2) = transpose_4x4(
          load_row4_u8(dst.add(2), zero),
          load_row4_u8(dst.add(stride + 2), zero),
          load_row4_u8(dst.add(stride * 2 + 2), zero),
          load_row4_u8(dst.add(stride * 3 + 2), zero),
        );
        if let Some((o0, o1, o2, o3)) =
          filter_size6_core(p2, p1, p0, q0, q1, q2, level, 0)
        {
          store_4x4_t_u8(dst.add(1), stride, o0, o1, o2, o3);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_v_size6_u16(
        dst: *mut u16, stride: usize, level: usize, bd: usize,
      ) {
        let (p2, p1, p0, q0) = transpose_4x4(
          load_row4_u16(dst),
          load_row4_u16(dst.add(stride)),
          load_row4_u16(dst.add(stride * 2)),
          load_row4_u16(dst.add(stride * 3)),
        );
        let (_, _, q1, q2) = transpose_4x4(
          load_row4_u16(dst.add(2)),
          load_row4_u16(dst.add(stride + 2)),
          load_row4_u16(dst.add(stride * 2 + 2)),
          load_row4_u16(dst.add(stride * 3 + 2)),
        );
        if let Some((o0, o1, o2, o3)) =
          filter_size6_core(p2, p1, p0, q0, q1, q2, level, bd - 8)
        {
          store_4x4_t_u16(dst.add(1), stride, o0, o1, o2, o3);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_h_size6_u8(
        dst: *mut u8, stride: usize, level: usize, bd: usize,
      ) {
        debug_assert_eq!(bd, 8);
        let zero = _mm_setzero_si128();
        let p2 = load_row4_u8(dst, zero);
        let p1 = load_row4_u8(dst.add(stride), zero);
        let p0 = load_row4_u8(dst.add(stride * 2), zero);
        let q0 = load_row4_u8(dst.add(stride * 3), zero);
        let q1 = load_row4_u8(dst.add(stride * 4), zero);
        let q2 = load_row4_u8(dst.add(stride * 5), zero);
        if let Some((o0, o1, o2, o3)) =
          filter_size6_core(p2, p1, p0, q0, q1, q2, level, 0)
        {
          store_row4_u8(dst.add(stride), o0);
          store_row4_u8(dst.add(stride * 2), o1);
          store_row4_u8(dst.add(stride * 3), o2);
          store_row4_u8(dst.add(stride * 4), o3);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_h_size6_u16(
        dst: *mut u16, stride: usize, level: usize, bd: usize,
      ) {
        let p2 = load_row4_u16(dst);
        let p1 = load_row4_u16(dst.add(stride));
        let p0 = load_row4_u16(dst.add(stride * 2));
        let q0 = load_row4_u16(dst.add(stride * 3));
        let q1 = load_row4_u16(dst.add(stride * 4));
        let q2 = load_row4_u16(dst.add(stride * 5));
        if let Some((o0, o1, o2, o3)) =
          filter_size6_core(p2, p1, p0, q0, q1, q2, level, bd - 8)
        {
          store_row4_u16(dst.add(stride), o0);
          store_row4_u16(dst.add(stride * 2), o1);
          store_row4_u16(dst.add(stride * 3), o2);
          store_row4_u16(dst.add(stride * 4), o3);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_v_size8_u8(
        dst: *mut u8, stride: usize, level: usize, bd: usize,
      ) {
        debug_assert_eq!(bd, 8);
        let zero = _mm_setzero_si128();
        let (p3, p2, p1, p0, q0, q1, q2, q3) = transpose_8x4(
          load_row8_u8(dst, zero),
          load_row8_u8(dst.add(stride), zero),
          load_row8_u8(dst.add(stride * 2), zero),
          load_row8_u8(dst.add(stride * 3), zero),
        );
        if let Some((o0, o1, o2, o3, o4, o5)) =
          filter_size8_core(p3, p2, p1, p0, q0, q1, q2, q3, level, 0)
        {
          store_4x4_t_u8(dst.add(1), stride, o0, o1, o2, o3);
          store_2x4_t_u8(dst.add(5), stride, o4, o5);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_v_size8_u16(
        dst: *mut u16, stride: usize, level: usize, bd: usize,
      ) {
        let (p3, p2, p1, p0, q0, q1, q2, q3) = transpose_8x4(
          load_row8_u16(dst),
          load_row8_u16(dst.add(stride)),
          load_row8_u16(dst.add(stride * 2)),
          load_row8_u16(dst.add(stride * 3)),
        );
        if let Some((o0, o1, o2, o3, o4, o5)) =
          filter_size8_core(p3, p2, p1, p0, q0, q1, q2, q3, level, bd - 8)
        {
          store_4x4_t_u16(dst.add(1), stride, o0, o1, o2, o3);
          store_2x4_t_u16(dst.add(5), stride, o4, o5);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_h_size8_u8(
        dst: *mut u8, stride: usize, level: usize, bd: usize,
      ) {
        debug_assert_eq!(bd, 8);
        let zero = _mm_setzero_si128();
        let p3 = load_row4_u8(dst, zero);
        let p2 = load_row4_u8(dst.add(stride), zero);
        let p1 = load_row4_u8(dst.add(stride * 2), zero);
        let p0 = load_row4_u8(dst.add(stride * 3), zero);
        let q0 = load_row4_u8(dst.add(stride * 4), zero);
        let q1 = load_row4_u8(dst.add(stride * 5), zero);
        let q2 = load_row4_u8(dst.add(stride * 6), zero);
        let q3 = load_row4_u8(dst.add(stride * 7), zero);
        if let Some((o0, o1, o2, o3, o4, o5)) =
          filter_size8_core(p3, p2, p1, p0, q0, q1, q2, q3, level, 0)
        {
          store_row4_u8(dst.add(stride), o0);
          store_row4_u8(dst.add(stride * 2), o1);
          store_row4_u8(dst.add(stride * 3), o2);
          store_row4_u8(dst.add(stride * 4), o3);
          store_row4_u8(dst.add(stride * 5), o4);
          store_row4_u8(dst.add(stride * 6), o5);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_h_size8_u16(
        dst: *mut u16, stride: usize, level: usize, bd: usize,
      ) {
        let p3 = load_row4_u16(dst);
        let p2 = load_row4_u16(dst.add(stride));
        let p1 = load_row4_u16(dst.add(stride * 2));
        let p0 = load_row4_u16(dst.add(stride * 3));
        let q0 = load_row4_u16(dst.add(stride * 4));
        let q1 = load_row4_u16(dst.add(stride * 5));
        let q2 = load_row4_u16(dst.add(stride * 6));
        let q3 = load_row4_u16(dst.add(stride * 7));
        if let Some((o0, o1, o2, o3, o4, o5)) =
          filter_size8_core(p3, p2, p1, p0, q0, q1, q2, q3, level, bd - 8)
        {
          store_row4_u16(dst.add(stride), o0);
          store_row4_u16(dst.add(stride * 2), o1);
          store_row4_u16(dst.add(stride * 3), o2);
          store_row4_u16(dst.add(stride * 4), o3);
          store_row4_u16(dst.add(stride * 5), o4);
          store_row4_u16(dst.add(stride * 6), o5);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_v_size14_u8(
        dst: *mut u8, stride: usize, level: usize, bd: usize,
      ) {
        debug_assert_eq!(bd, 8);
        let zero = _mm_setzero_si128();
        let (p6, p5, p4, p3, p2, p1, p0, q0) = transpose_8x4(
          load_row8_u8(dst, zero),
          load_row8_u8(dst.add(stride), zero),
          load_row8_u8(dst.add(stride * 2), zero),
          load_row8_u8(dst.add(stride * 3), zero),
        );
        let (_, _, q1, q2, q3, q4, q5, q6) = transpose_8x4(
          load_row8_u8(dst.add(6), zero),
          load_row8_u8(dst.add(stride + 6), zero),
          load_row8_u8(dst.add(stride * 2 + 6), zero),
          load_row8_u8(dst.add(stride * 3 + 6), zero),
        );
        if let Some(o) = filter_size14_core(
          p6,
          p5,
          p4,
          p3,
          p2,
          p1,
          p0,
          q0,
          q1,
          q2,
          q3,
          q4,
          q5,
          q6,
          level,
          0,
        ) {
          store_4x4_t_u8(dst.add(1), stride, o[0], o[1], o[2], o[3]);
          store_4x4_t_u8(dst.add(5), stride, o[4], o[5], o[6], o[7]);
          store_4x4_t_u8(dst.add(9), stride, o[8], o[9], o[10], o[11]);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_v_size14_u16(
        dst: *mut u16, stride: usize, level: usize, bd: usize,
      ) {
        let (p6, p5, p4, p3, p2, p1, p0, q0) = transpose_8x4(
          load_row8_u16(dst),
          load_row8_u16(dst.add(stride)),
          load_row8_u16(dst.add(stride * 2)),
          load_row8_u16(dst.add(stride * 3)),
        );
        let (_, _, q1, q2, q3, q4, q5, q6) = transpose_8x4(
          load_row8_u16(dst.add(6)),
          load_row8_u16(dst.add(stride + 6)),
          load_row8_u16(dst.add(stride * 2 + 6)),
          load_row8_u16(dst.add(stride * 3 + 6)),
        );
        if let Some(o) = filter_size14_core(
          p6,
          p5,
          p4,
          p3,
          p2,
          p1,
          p0,
          q0,
          q1,
          q2,
          q3,
          q4,
          q5,
          q6,
          level,
          bd - 8,
        ) {
          store_4x4_t_u16(dst.add(1), stride, o[0], o[1], o[2], o[3]);
          store_4x4_t_u16(dst.add(5), stride, o[4], o[5], o[6], o[7]);
          store_4x4_t_u16(dst.add(9), stride, o[8], o[9], o[10], o[11]);
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_h_size14_u8(
        dst: *mut u8, stride: usize, level: usize, bd: usize,
      ) {
        debug_assert_eq!(bd, 8);
        let zero = _mm_setzero_si128();
        let p6 = load_row4_u8(dst, zero);
        let p5 = load_row4_u8(dst.add(stride), zero);
        let p4 = load_row4_u8(dst.add(stride * 2), zero);
        let p3 = load_row4_u8(dst.add(stride * 3), zero);
        let p2 = load_row4_u8(dst.add(stride * 4), zero);
        let p1 = load_row4_u8(dst.add(stride * 5), zero);
        let p0 = load_row4_u8(dst.add(stride * 6), zero);
        let q0 = load_row4_u8(dst.add(stride * 7), zero);
        let q1 = load_row4_u8(dst.add(stride * 8), zero);
        let q2 = load_row4_u8(dst.add(stride * 9), zero);
        let q3 = load_row4_u8(dst.add(stride * 10), zero);
        let q4 = load_row4_u8(dst.add(stride * 11), zero);
        let q5 = load_row4_u8(dst.add(stride * 12), zero);
        let q6 = load_row4_u8(dst.add(stride * 13), zero);
        if let Some(o) = filter_size14_core(
          p6,
          p5,
          p4,
          p3,
          p2,
          p1,
          p0,
          q0,
          q1,
          q2,
          q3,
          q4,
          q5,
          q6,
          level,
          0,
        ) {
          for k in 0..12 {
            store_row4_u8(dst.add(stride * (k + 1)), o[k]);
          }
        }
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn deblock_h_size14_u16(
        dst: *mut u16, stride: usize, level: usize, bd: usize,
      ) {
        let p6 = load_row4_u16(dst);
        let p5 = load_row4_u16(dst.add(stride));
        let p4 = load_row4_u16(dst.add(stride * 2));
        let p3 = load_row4_u16(dst.add(stride * 3));
        let p2 = load_row4_u16(dst.add(stride * 4));
        let p1 = load_row4_u16(dst.add(stride * 5));
        let p0 = load_row4_u16(dst.add(stride * 6));
        let q0 = load_row4_u16(dst.add(stride * 7));
        let q1 = load_row4_u16(dst.add(stride * 8));
        let q2 = load_row4_u16(dst.add(stride * 9));
        let q3 = load_row4_u16(dst.add(stride * 10));
        let q4 = load_row4_u16(dst.add(stride * 11));
        let q5 = load_row4_u16(dst.add(stride * 12));
        let q6 = load_row4_u16(dst.add(stride * 13));
        if let Some(o) = filter_size14_core(
          p6,
          p5,
          p4,
          p3,
          p2,
          p1,
          p0,
          q0,
          q1,
          q2,
          q3,
          q4,
          q5,
          q6,
          level,
          bd - 8,
        ) {
          for k in 0..12 {
            store_row4_u16(dst.add(stride * (k + 1)), o[k]);
          }
        }
      }

      // ---- 4-line SIMD SSE tally kernels (mul-hi /3 + madd + outer-tap cancel) ----

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn sse2_taps(
        a0: __m128i, b0: __m128i, a1: __m128i, b1: __m128i,
      ) -> __m128i {
        let d0 = _mm_sub_epi16(a0, b0);
        let d1 = _mm_sub_epi16(a1, b1);
        let pair = _mm_unpacklo_epi16(d0, d1);
        _mm_madd_epi16(pair, pair)
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn hsum_i32x4(v: __m128i) -> i64 {
        let t = _mm_add_epi32(v, _mm_srli_si128::<8>(v));
        _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_srli_si128::<4>(t))) as i64
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn i32x4_to_array(v: __m128i) -> [i32; 4] {
        let lo = _mm_cvtsi128_si64(v) as u64;
        let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(v)) as u64;
        [lo as i32, (lo >> 32) as i32, hi as i32, (hi >> 32) as i32]
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn compute_mask_nhev<const SHIFT_ZERO: bool>(
        adj: __m128i, inner: __m128i, p1: __m128i, p0: __m128i, q0: __m128i,
        q1: __m128i, shift: usize,
      ) -> (__m128i, __m128i) {
        let d0 = abs_diff_i16(p0, q0);
        let d1 = abs_diff_i16(p1, q1);
        let bl = _mm_add_epi16(_mm_add_epi16(d0, d0), _mm_srli_epi16(d1, 1));
        let (lim_lvl, bl_q, inner_q) = if SHIFT_ZERO {
          (adj, bl, inner)
        } else {
          let round = _mm_set1_epi16(((1usize << shift) - 1) as i16);
          let sh = _mm_cvtsi32_si128(shift as i32);
          (
            _mm_srl_epi16(_mm_add_epi16(adj, round), sh),
            _mm_srl_epi16(_mm_add_epi16(bl, round), sh),
            _mm_srl_epi16(_mm_add_epi16(inner, round), sh),
          )
        };
        // Exact floor(max(bl_q - 2, 0) / 3) for all bl_q <= 767 (max 640 at 12-bit).
        let x = _mm_subs_epu16(bl_q, _mm_set1_epi16(2));
        let blim_lvl = _mm_mulhi_epu16(x, _mm_set1_epi16(21846));
        let v1 = _mm_set1_epi16(1);
        let v64 = _mm_set1_epi16(64);
        let mask_v =
          clamp_i16(_mm_max_epi16(lim_lvl, blim_lvl), v1, v64);
        let thr_lvl = _mm_slli_epi16(inner_q, 4);
        let nhev_v = clamp_i16(thr_lvl, mask_v, v64);
        (mask_v, nhev_v)
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn sse_narrow_deltas_4(
        p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, a_p1: __m128i,
        a_p0: __m128i, a_q0: __m128i, a_q1: __m128i, orig_mid2: __m128i,
        orig_mid4: __m128i, mask_v: __m128i, nhev_v: __m128i,
        nf_active: i32, shift: usize,
      ) -> ([i32; 4], [i32; 4]) {
        let v64 = _mm_set1_epi16(64);
        let need_n2 =
          _mm_movemask_epi8(_mm_cmplt_epi16(mask_v, nhev_v)) & nf_active;
        let need_n4 =
          _mm_movemask_epi8(_mm_cmplt_epi16(nhev_v, v64)) & nf_active;

        let d_n2 = if need_n2 != 0 {
          let (n2_p0, n2_q0) = narrow2_4(p1, p0, q0, q1, shift);
          let s2 = sse2_taps(a_p0, n2_p0, a_q0, n2_q0);
          i32x4_to_array(_mm_sub_epi32(s2, orig_mid2))
        } else {
          [0; 4]
        };

        let d_n4 = if need_n4 != 0 {
          let (n4_p1, n4_p0, n4_q0, n4_q1) = narrow4_4(p1, p0, q0, q1, shift);
          let s4 = _mm_add_epi32(
            sse2_taps(a_p1, n4_p1, a_q1, n4_q1),
            sse2_taps(a_p0, n4_p0, a_q0, n4_q0),
          );
          i32x4_to_array(_mm_sub_epi32(s4, orig_mid4))
        } else {
          [0; 4]
        };
        (d_n2, d_n4)
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn sse_size4_core<const SHIFT_ZERO: bool>(
        p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i, a0: __m128i,
        a1: __m128i, a2: __m128i, a3: __m128i,
        tally: &mut [i64; MAX_LOOP_FILTER + 2], shift: usize,
      ) {
        let orig_mid2 = sse2_taps(a1, p0, a2, q0);
        let orig_all = _mm_add_epi32(orig_mid2, sse2_taps(a0, p1, a3, q1));
        tally[0] += hsum_i32x4(orig_all);

        let inner = _mm_max_epi16(abs_diff_i16(p1, p0), abs_diff_i16(q1, q0));
        let (mask_v, nhev_v) =
          compute_mask_nhev::<SHIFT_ZERO>(inner, inner, p1, p0, q0, q1, shift);
        let m_u64 = _mm_cvtsi128_si64(mask_v) as u64;
        if m_u64 == 0x0040_0040_0040_0040 {
          return;
        }
        let nh_u64 = _mm_cvtsi128_si64(nhev_v) as u64;
        let v64 = _mm_set1_epi16(64);
        let active_bits =
          _mm_movemask_epi8(_mm_cmplt_epi16(mask_v, v64)) & 0xFF;
        let (d_n2, d_n4) = sse_narrow_deltas_4(
          p1,
          p0,
          q0,
          q1,
          a0,
          a1,
          a2,
          a3,
          orig_mid2,
          orig_all,
          mask_v,
          nhev_v,
          active_bits,
          shift,
        );
        for l in 0..4 {
          let m = ((m_u64 >> (l * 16)) & 0xFFFF) as usize;
          if m < 64 {
            let nh = ((nh_u64 >> (l * 16)) & 0xFFFF) as usize;
            let d1 = if nh != m { d_n2[l] as i64 } else { 0 };
            let d2 = if nh <= 63 { d_n4[l] as i64 - d1 } else { -d1 };
            tally[m] += d1;
            tally[nh] += d2;
          }
        }
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn sse_size6_core<const SHIFT_ZERO: bool>(
        p2: __m128i, p1: __m128i, p0: __m128i, q0: __m128i, q1: __m128i,
        q2: __m128i, a0: __m128i, a1: __m128i, a2: __m128i, a3: __m128i,
        tally: &mut [i64; MAX_LOOP_FILTER + 2], shift: usize,
      ) {
        let orig_mid2 = sse2_taps(a1, p0, a2, q0);
        let orig_all = _mm_add_epi32(orig_mid2, sse2_taps(a0, p1, a3, q1));
        tally[0] += hsum_i32x4(orig_all);

        let d10 = abs_diff_i16(p1, p0);
        let dq10 = abs_diff_i16(q1, q0);
        let inner = _mm_max_epi16(d10, dq10);
        let adj = _mm_max_epi16(
          inner,
          _mm_max_epi16(abs_diff_i16(p2, p1), abs_diff_i16(q2, q1)),
        );
        let (mask_v, nhev_v) =
          compute_mask_nhev::<SHIFT_ZERO>(adj, inner, p1, p0, q0, q1, shift);
        let m_u64 = _mm_cvtsi128_si64(mask_v) as u64;
        if m_u64 == 0x0040_0040_0040_0040 {
          return;
        }
        let v64 = _mm_set1_epi16(64);
        let active_bits =
          _mm_movemask_epi8(_mm_cmplt_epi16(mask_v, v64)) & 0xFF;
        let flat = _mm_set1_epi16(1i16 << shift);
        let f6_max = _mm_max_epi16(
          inner,
          _mm_max_epi16(abs_diff_i16(p2, p0), abs_diff_i16(q2, q0)),
        );
        let flat_fail = _mm_movemask_epi8(_mm_cmpgt_epi16(f6_max, flat)) & 0xFF;
        let flat_bits = (!flat_fail) & 0xFF;
        let flat_active = flat_bits & active_bits;
        let nf_active = flat_fail & active_bits;

        let d_wide = if flat_active != 0 {
          let (w0, w1, w2, w3) = wide6_4(p2, p1, p0, q0, q1, q2);
          let sw =
            _mm_add_epi32(sse2_taps(a0, w0, a1, w1), sse2_taps(a2, w2, a3, w3));
          i32x4_to_array(_mm_sub_epi32(sw, orig_all))
        } else {
          [0; 4]
        };

        let (d_n2, d_n4) = if nf_active != 0 {
          sse_narrow_deltas_4(
            p1, p0, q0, q1, a0, a1, a2, a3, orig_mid2, orig_all, mask_v,
            nhev_v, nf_active, shift,
          )
        } else {
          ([0; 4], [0; 4])
        };

        let nh_u64 = _mm_cvtsi128_si64(nhev_v) as u64;
        for l in 0..4 {
          let m = ((m_u64 >> (l * 16)) & 0xFFFF) as usize;
          if m < 64 {
            if (flat_bits & (1 << (l * 2))) != 0 {
              tally[m] += d_wide[l] as i64;
            } else {
              let nh = ((nh_u64 >> (l * 16)) & 0xFFFF) as usize;
              let d1 = if nh != m { d_n2[l] as i64 } else { 0 };
              let d2 = if nh <= 63 { d_n4[l] as i64 - d1 } else { -d1 };
              tally[m] += d1;
              tally[nh] += d2;
            }
          }
        }
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn sse_size8_core<const SHIFT_ZERO: bool>(
        p3: __m128i, p2: __m128i, p1: __m128i, p0: __m128i, q0: __m128i,
        q1: __m128i, q2: __m128i, q3: __m128i, a0: __m128i, a1: __m128i,
        a2: __m128i, a3: __m128i, a4: __m128i, a5: __m128i,
        tally: &mut [i64; MAX_LOOP_FILTER + 2], shift: usize,
      ) {
        let orig_mid2 = sse2_taps(a2, p0, a3, q0);
        let orig_mid4 = _mm_add_epi32(orig_mid2, sse2_taps(a1, p1, a4, q1));
        let orig_all = _mm_add_epi32(orig_mid4, sse2_taps(a0, p2, a5, q2));
        tally[0] += hsum_i32x4(orig_all);

        let d10 = abs_diff_i16(p1, p0);
        let dq10 = abs_diff_i16(q1, q0);
        let inner = _mm_max_epi16(d10, dq10);
        let adj = _mm_max_epi16(
          inner,
          _mm_max_epi16(
            _mm_max_epi16(abs_diff_i16(p3, p2), abs_diff_i16(p2, p1)),
            _mm_max_epi16(abs_diff_i16(q3, q2), abs_diff_i16(q2, q1)),
          ),
        );
        let (mask_v, nhev_v) =
          compute_mask_nhev::<SHIFT_ZERO>(adj, inner, p1, p0, q0, q1, shift);
        let m_u64 = _mm_cvtsi128_si64(mask_v) as u64;
        if m_u64 == 0x0040_0040_0040_0040 {
          return;
        }
        let v64 = _mm_set1_epi16(64);
        let active_bits =
          _mm_movemask_epi8(_mm_cmplt_epi16(mask_v, v64)) & 0xFF;
        let flat = _mm_set1_epi16(1i16 << shift);
        let f8_max = _mm_max_epi16(
          inner,
          _mm_max_epi16(
            _mm_max_epi16(abs_diff_i16(p2, p0), abs_diff_i16(q2, q0)),
            _mm_max_epi16(abs_diff_i16(p3, p0), abs_diff_i16(q3, q0)),
          ),
        );
        let flat_fail = _mm_movemask_epi8(_mm_cmpgt_epi16(f8_max, flat)) & 0xFF;
        let flat_bits = (!flat_fail) & 0xFF;
        let flat_active = flat_bits & active_bits;
        let nf_active = flat_fail & active_bits;

        let d_wide = if flat_active != 0 {
          let (w0, w1, w2, w3, w4, w5) =
            wide8_6(p3, p2, p1, p0, q0, q1, q2, q3);
          let sw = _mm_add_epi32(
            _mm_add_epi32(sse2_taps(a0, w0, a1, w1), sse2_taps(a2, w2, a3, w3)),
            sse2_taps(a4, w4, a5, w5),
          );
          i32x4_to_array(_mm_sub_epi32(sw, orig_all))
        } else {
          [0; 4]
        };

        let (d_n2, d_n4) = if nf_active != 0 {
          sse_narrow_deltas_4(
            p1, p0, q0, q1, a1, a2, a3, a4, orig_mid2, orig_mid4, mask_v,
            nhev_v, nf_active, shift,
          )
        } else {
          ([0; 4], [0; 4])
        };

        let nh_u64 = _mm_cvtsi128_si64(nhev_v) as u64;
        for l in 0..4 {
          let m = ((m_u64 >> (l * 16)) & 0xFFFF) as usize;
          if m < 64 {
            if (flat_bits & (1 << (l * 2))) != 0 {
              tally[m] += d_wide[l] as i64;
            } else {
              let nh = ((nh_u64 >> (l * 16)) & 0xFFFF) as usize;
              let d1 = if nh != m { d_n2[l] as i64 } else { 0 };
              let d2 = if nh <= 63 { d_n4[l] as i64 - d1 } else { -d1 };
              tally[m] += d1;
              tally[nh] += d2;
            }
          }
        }
      }

      #[inline(always)]
      #[target_feature(enable = $feat)]
      unsafe fn sse_size14_core<const SHIFT_ZERO: bool>(
        p: [__m128i; 14], a: [__m128i; 12],
        tally: &mut [i64; MAX_LOOP_FILTER + 2], shift: usize,
      ) {
        let orig_mid2 = sse2_taps(a[5], p[6], a[6], p[7]);
        let orig_mid4 = _mm_add_epi32(orig_mid2, sse2_taps(a[4], p[5], a[7], p[8]));
        let orig_mid6 = _mm_add_epi32(orig_mid4, sse2_taps(a[3], p[4], a[8], p[9]));
        let orig_out6 = _mm_add_epi32(
          _mm_add_epi32(
            sse2_taps(a[0], p[1], a[1], p[2]),
            sse2_taps(a[2], p[3], a[9], p[10]),
          ),
          sse2_taps(a[10], p[11], a[11], p[12]),
        );
        let orig_all = _mm_add_epi32(orig_mid6, orig_out6);
        tally[0] += hsum_i32x4(orig_all);

        let d10 = abs_diff_i16(p[5], p[6]);
        let dq10 = abs_diff_i16(p[8], p[7]);
        let inner = _mm_max_epi16(d10, dq10);
        let adj = _mm_max_epi16(
          inner,
          _mm_max_epi16(
            _mm_max_epi16(abs_diff_i16(p[3], p[4]), abs_diff_i16(p[4], p[5])),
            _mm_max_epi16(
              abs_diff_i16(p[10], p[9]),
              abs_diff_i16(p[9], p[8]),
            ),
          ),
        );
        let (mask_v, nhev_v) = compute_mask_nhev::<SHIFT_ZERO>(
          adj, inner, p[5], p[6], p[7], p[8], shift,
        );
        let m_u64 = _mm_cvtsi128_si64(mask_v) as u64;
        if m_u64 == 0x0040_0040_0040_0040 {
          return;
        }
        let v64 = _mm_set1_epi16(64);
        let active_bits =
          _mm_movemask_epi8(_mm_cmplt_epi16(mask_v, v64)) & 0xFF;
        let flat = _mm_set1_epi16(1i16 << shift);
        let f8_max = _mm_max_epi16(
          inner,
          _mm_max_epi16(
            _mm_max_epi16(abs_diff_i16(p[4], p[6]), abs_diff_i16(p[9], p[7])),
            _mm_max_epi16(abs_diff_i16(p[3], p[6]), abs_diff_i16(p[10], p[7])),
          ),
        );
        let f8_fail = _mm_movemask_epi8(_mm_cmpgt_epi16(f8_max, flat)) & 0xFF;
        let f8_bits = (!f8_fail) & 0xFF;
        let f8_active = f8_bits & active_bits;
        let nf_active = f8_fail & active_bits;

        let mut f14_bits = 0i32;
        let mut d_w14 = [0i32; 4];
        let mut d_w8 = [0i32; 4];

        if f8_active != 0 {
          let f14_max = _mm_max_epi16(
            _mm_max_epi16(abs_diff_i16(p[2], p[6]), abs_diff_i16(p[11], p[7])),
            _mm_max_epi16(
              _mm_max_epi16(
                abs_diff_i16(p[1], p[6]),
                abs_diff_i16(p[12], p[7]),
              ),
              _mm_max_epi16(
                abs_diff_i16(p[0], p[6]),
                abs_diff_i16(p[13], p[7]),
              ),
            ),
          );
          let f14_fail =
            _mm_movemask_epi8(_mm_cmpgt_epi16(f14_max, flat)) & 0xFF;
          f14_bits = (!f14_fail) & 0xFF;
          let f14_active = f14_bits & f8_active;
          let w8_active = f14_fail & f8_active;

          if f14_active != 0 {
            let w = wide14_12(
              p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
              p[10], p[11], p[12], p[13],
            );
            let sw14 = _mm_add_epi32(
              _mm_add_epi32(
                _mm_add_epi32(
                  sse2_taps(a[0], w[0], a[1], w[1]),
                  sse2_taps(a[2], w[2], a[3], w[3]),
                ),
                sse2_taps(a[4], w[4], a[5], w[5]),
              ),
              _mm_add_epi32(
                _mm_add_epi32(
                  sse2_taps(a[6], w[6], a[7], w[7]),
                  sse2_taps(a[8], w[8], a[9], w[9]),
                ),
                sse2_taps(a[10], w[10], a[11], w[11]),
              ),
            );
            d_w14 = i32x4_to_array(_mm_sub_epi32(sw14, orig_all));
          }
          if w8_active != 0 {
            let (w0, w1, w2, w3, w4, w5) =
              wide8_6(p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]);
            let sw8 = _mm_add_epi32(
              _mm_add_epi32(
                sse2_taps(a[3], w0, a[4], w1),
                sse2_taps(a[5], w2, a[6], w3),
              ),
              sse2_taps(a[7], w4, a[8], w5),
            );
            d_w8 = i32x4_to_array(_mm_sub_epi32(sw8, orig_mid6));
          }
        }

        let (d_n2, d_n4) = if nf_active != 0 {
          sse_narrow_deltas_4(
            p[5], p[6], p[7], p[8], a[4], a[5], a[6], a[7], orig_mid2,
            orig_mid4, mask_v, nhev_v, nf_active, shift,
          )
        } else {
          ([0; 4], [0; 4])
        };

        let nh_u64 = _mm_cvtsi128_si64(nhev_v) as u64;
        for l in 0..4 {
          let m = ((m_u64 >> (l * 16)) & 0xFFFF) as usize;
          if m < 64 {
            let bit = 1 << (l * 2);
            if (f8_bits & bit) != 0 {
              if (f14_bits & bit) != 0 {
                tally[m] += d_w14[l] as i64;
              } else {
                tally[m] += d_w8[l] as i64;
              }
            } else {
              let nh = ((nh_u64 >> (l * 16)) & 0xFFFF) as usize;
              let d1 = if nh != m { d_n2[l] as i64 } else { 0 };
              let d2 = if nh <= 63 { d_n4[l] as i64 - d1 } else { -d1 };
              tally[m] += d1;
              tally[nh] += d2;
            }
          }
        }
      }

      // ---- SSE entry points (u8 and u16) ----

      #[target_feature(enable = $feat)]
      pub unsafe fn sse_size4_u8(
        rec: *const u8, rec_stride: usize, src: *const u8, src_stride: usize,
        tally: &mut [i64; MAX_LOOP_FILTER + 2], horizontal_p: bool, bd: usize,
      ) {
        let zero = _mm_setzero_si128();
        let (p1, p0, q0, q1, a0, a1, a2, a3) = if horizontal_p {
          (
            load_row4_u8(rec, zero),
            load_row4_u8(rec.add(rec_stride), zero),
            load_row4_u8(rec.add(rec_stride * 2), zero),
            load_row4_u8(rec.add(rec_stride * 3), zero),
            load_row4_u8(src, zero),
            load_row4_u8(src.add(src_stride), zero),
            load_row4_u8(src.add(src_stride * 2), zero),
            load_row4_u8(src.add(src_stride * 3), zero),
          )
        } else {
          let (p1, p0, q0, q1) = transpose_4x4(
            load_row4_u8(rec, zero),
            load_row4_u8(rec.add(rec_stride), zero),
            load_row4_u8(rec.add(rec_stride * 2), zero),
            load_row4_u8(rec.add(rec_stride * 3), zero),
          );
          let (a0, a1, a2, a3) = transpose_4x4(
            load_row4_u8(src, zero),
            load_row4_u8(src.add(src_stride), zero),
            load_row4_u8(src.add(src_stride * 2), zero),
            load_row4_u8(src.add(src_stride * 3), zero),
          );
          (p1, p0, q0, q1, a0, a1, a2, a3)
        };
        sse_size4_core::<true>(p1, p0, q0, q1, a0, a1, a2, a3, tally, bd - 8);
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn sse_size4_u16(
        rec: *const u16, rec_stride: usize, src: *const u16,
        src_stride: usize, tally: &mut [i64; MAX_LOOP_FILTER + 2],
        horizontal_p: bool, bd: usize,
      ) {
        let (p1, p0, q0, q1, a0, a1, a2, a3) = if horizontal_p {
          (
            load_row4_u16(rec),
            load_row4_u16(rec.add(rec_stride)),
            load_row4_u16(rec.add(rec_stride * 2)),
            load_row4_u16(rec.add(rec_stride * 3)),
            load_row4_u16(src),
            load_row4_u16(src.add(src_stride)),
            load_row4_u16(src.add(src_stride * 2)),
            load_row4_u16(src.add(src_stride * 3)),
          )
        } else {
          let (p1, p0, q0, q1) = transpose_4x4(
            load_row4_u16(rec),
            load_row4_u16(rec.add(rec_stride)),
            load_row4_u16(rec.add(rec_stride * 2)),
            load_row4_u16(rec.add(rec_stride * 3)),
          );
          let (a0, a1, a2, a3) = transpose_4x4(
            load_row4_u16(src),
            load_row4_u16(src.add(src_stride)),
            load_row4_u16(src.add(src_stride * 2)),
            load_row4_u16(src.add(src_stride * 3)),
          );
          (p1, p0, q0, q1, a0, a1, a2, a3)
        };
        sse_size4_core::<false>(p1, p0, q0, q1, a0, a1, a2, a3, tally, bd - 8);
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn sse_size6_u8(
        rec: *const u8, rec_stride: usize, src: *const u8, src_stride: usize,
        tally: &mut [i64; MAX_LOOP_FILTER + 2], horizontal_p: bool, bd: usize,
      ) {
        let zero = _mm_setzero_si128();
        let (p2, p1, p0, q0, q1, q2, a0, a1, a2, a3) = if horizontal_p {
          (
            load_row4_u8(rec, zero),
            load_row4_u8(rec.add(rec_stride), zero),
            load_row4_u8(rec.add(rec_stride * 2), zero),
            load_row4_u8(rec.add(rec_stride * 3), zero),
            load_row4_u8(rec.add(rec_stride * 4), zero),
            load_row4_u8(rec.add(rec_stride * 5), zero),
            load_row4_u8(src.add(src_stride), zero),
            load_row4_u8(src.add(src_stride * 2), zero),
            load_row4_u8(src.add(src_stride * 3), zero),
            load_row4_u8(src.add(src_stride * 4), zero),
          )
        } else {
          let (p2, p1, p0, q0) = transpose_4x4(
            load_row4_u8(rec, zero),
            load_row4_u8(rec.add(rec_stride), zero),
            load_row4_u8(rec.add(rec_stride * 2), zero),
            load_row4_u8(rec.add(rec_stride * 3), zero),
          );
          let (_, _, q1, q2) = transpose_4x4(
            load_row4_u8(rec.add(2), zero),
            load_row4_u8(rec.add(rec_stride + 2), zero),
            load_row4_u8(rec.add(rec_stride * 2 + 2), zero),
            load_row4_u8(rec.add(rec_stride * 3 + 2), zero),
          );
          let (a0, a1, a2, a3) = transpose_4x4(
            load_row4_u8(src.add(1), zero),
            load_row4_u8(src.add(src_stride + 1), zero),
            load_row4_u8(src.add(src_stride * 2 + 1), zero),
            load_row4_u8(src.add(src_stride * 3 + 1), zero),
          );
          (p2, p1, p0, q0, q1, q2, a0, a1, a2, a3)
        };
        sse_size6_core::<true>(
          p2,
          p1,
          p0,
          q0,
          q1,
          q2,
          a0,
          a1,
          a2,
          a3,
          tally,
          bd - 8,
        );
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn sse_size6_u16(
        rec: *const u16, rec_stride: usize, src: *const u16,
        src_stride: usize, tally: &mut [i64; MAX_LOOP_FILTER + 2],
        horizontal_p: bool, bd: usize,
      ) {
        let (p2, p1, p0, q0, q1, q2, a0, a1, a2, a3) = if horizontal_p {
          (
            load_row4_u16(rec),
            load_row4_u16(rec.add(rec_stride)),
            load_row4_u16(rec.add(rec_stride * 2)),
            load_row4_u16(rec.add(rec_stride * 3)),
            load_row4_u16(rec.add(rec_stride * 4)),
            load_row4_u16(rec.add(rec_stride * 5)),
            load_row4_u16(src.add(src_stride)),
            load_row4_u16(src.add(src_stride * 2)),
            load_row4_u16(src.add(src_stride * 3)),
            load_row4_u16(src.add(src_stride * 4)),
          )
        } else {
          let (p2, p1, p0, q0) = transpose_4x4(
            load_row4_u16(rec),
            load_row4_u16(rec.add(rec_stride)),
            load_row4_u16(rec.add(rec_stride * 2)),
            load_row4_u16(rec.add(rec_stride * 3)),
          );
          let (_, _, q1, q2) = transpose_4x4(
            load_row4_u16(rec.add(2)),
            load_row4_u16(rec.add(rec_stride + 2)),
            load_row4_u16(rec.add(rec_stride * 2 + 2)),
            load_row4_u16(rec.add(rec_stride * 3 + 2)),
          );
          let (a0, a1, a2, a3) = transpose_4x4(
            load_row4_u16(src.add(1)),
            load_row4_u16(src.add(src_stride + 1)),
            load_row4_u16(src.add(src_stride * 2 + 1)),
            load_row4_u16(src.add(src_stride * 3 + 1)),
          );
          (p2, p1, p0, q0, q1, q2, a0, a1, a2, a3)
        };
        sse_size6_core::<false>(
          p2,
          p1,
          p0,
          q0,
          q1,
          q2,
          a0,
          a1,
          a2,
          a3,
          tally,
          bd - 8,
        );
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn sse_size8_u8(
        rec: *const u8, rec_stride: usize, src: *const u8, src_stride: usize,
        tally: &mut [i64; MAX_LOOP_FILTER + 2], horizontal_p: bool, bd: usize,
      ) {
        let zero = _mm_setzero_si128();
        let (p3, p2, p1, p0, q0, q1, q2, q3, a0, a1, a2, a3, a4, a5) =
          if horizontal_p {
            (
              load_row4_u8(rec, zero),
              load_row4_u8(rec.add(rec_stride), zero),
              load_row4_u8(rec.add(rec_stride * 2), zero),
              load_row4_u8(rec.add(rec_stride * 3), zero),
              load_row4_u8(rec.add(rec_stride * 4), zero),
              load_row4_u8(rec.add(rec_stride * 5), zero),
              load_row4_u8(rec.add(rec_stride * 6), zero),
              load_row4_u8(rec.add(rec_stride * 7), zero),
              load_row4_u8(src.add(src_stride), zero),
              load_row4_u8(src.add(src_stride * 2), zero),
              load_row4_u8(src.add(src_stride * 3), zero),
              load_row4_u8(src.add(src_stride * 4), zero),
              load_row4_u8(src.add(src_stride * 5), zero),
              load_row4_u8(src.add(src_stride * 6), zero),
            )
          } else {
            let (p3, p2, p1, p0, q0, q1, q2, q3) = transpose_8x4(
              load_row8_u8(rec, zero),
              load_row8_u8(rec.add(rec_stride), zero),
              load_row8_u8(rec.add(rec_stride * 2), zero),
              load_row8_u8(rec.add(rec_stride * 3), zero),
            );
            let (_, a0, a1, a2, a3, a4, a5, _) = transpose_8x4(
              load_row8_u8(src, zero),
              load_row8_u8(src.add(src_stride), zero),
              load_row8_u8(src.add(src_stride * 2), zero),
              load_row8_u8(src.add(src_stride * 3), zero),
            );
            (p3, p2, p1, p0, q0, q1, q2, q3, a0, a1, a2, a3, a4, a5)
          };
        sse_size8_core::<true>(
          p3,
          p2,
          p1,
          p0,
          q0,
          q1,
          q2,
          q3,
          a0,
          a1,
          a2,
          a3,
          a4,
          a5,
          tally,
          bd - 8,
        );
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn sse_size8_u16(
        rec: *const u16, rec_stride: usize, src: *const u16,
        src_stride: usize, tally: &mut [i64; MAX_LOOP_FILTER + 2],
        horizontal_p: bool, bd: usize,
      ) {
        let (p3, p2, p1, p0, q0, q1, q2, q3, a0, a1, a2, a3, a4, a5) =
          if horizontal_p {
            (
              load_row4_u16(rec),
              load_row4_u16(rec.add(rec_stride)),
              load_row4_u16(rec.add(rec_stride * 2)),
              load_row4_u16(rec.add(rec_stride * 3)),
              load_row4_u16(rec.add(rec_stride * 4)),
              load_row4_u16(rec.add(rec_stride * 5)),
              load_row4_u16(rec.add(rec_stride * 6)),
              load_row4_u16(rec.add(rec_stride * 7)),
              load_row4_u16(src.add(src_stride)),
              load_row4_u16(src.add(src_stride * 2)),
              load_row4_u16(src.add(src_stride * 3)),
              load_row4_u16(src.add(src_stride * 4)),
              load_row4_u16(src.add(src_stride * 5)),
              load_row4_u16(src.add(src_stride * 6)),
            )
          } else {
            let (p3, p2, p1, p0, q0, q1, q2, q3) = transpose_8x4(
              load_row8_u16(rec),
              load_row8_u16(rec.add(rec_stride)),
              load_row8_u16(rec.add(rec_stride * 2)),
              load_row8_u16(rec.add(rec_stride * 3)),
            );
            let (_, a0, a1, a2, a3, a4, a5, _) = transpose_8x4(
              load_row8_u16(src),
              load_row8_u16(src.add(src_stride)),
              load_row8_u16(src.add(src_stride * 2)),
              load_row8_u16(src.add(src_stride * 3)),
            );
            (p3, p2, p1, p0, q0, q1, q2, q3, a0, a1, a2, a3, a4, a5)
          };
        sse_size8_core::<false>(
          p3,
          p2,
          p1,
          p0,
          q0,
          q1,
          q2,
          q3,
          a0,
          a1,
          a2,
          a3,
          a4,
          a5,
          tally,
          bd - 8,
        );
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn sse_size14_u8(
        rec: *const u8, rec_stride: usize, src: *const u8, src_stride: usize,
        tally: &mut [i64; MAX_LOOP_FILTER + 2], horizontal_p: bool, bd: usize,
      ) {
        let zero = _mm_setzero_si128();
        let (p, a) = if horizontal_p {
          let p = [
            load_row4_u8(rec, zero),
            load_row4_u8(rec.add(rec_stride), zero),
            load_row4_u8(rec.add(rec_stride * 2), zero),
            load_row4_u8(rec.add(rec_stride * 3), zero),
            load_row4_u8(rec.add(rec_stride * 4), zero),
            load_row4_u8(rec.add(rec_stride * 5), zero),
            load_row4_u8(rec.add(rec_stride * 6), zero),
            load_row4_u8(rec.add(rec_stride * 7), zero),
            load_row4_u8(rec.add(rec_stride * 8), zero),
            load_row4_u8(rec.add(rec_stride * 9), zero),
            load_row4_u8(rec.add(rec_stride * 10), zero),
            load_row4_u8(rec.add(rec_stride * 11), zero),
            load_row4_u8(rec.add(rec_stride * 12), zero),
            load_row4_u8(rec.add(rec_stride * 13), zero),
          ];
          let a = [
            load_row4_u8(src.add(src_stride), zero),
            load_row4_u8(src.add(src_stride * 2), zero),
            load_row4_u8(src.add(src_stride * 3), zero),
            load_row4_u8(src.add(src_stride * 4), zero),
            load_row4_u8(src.add(src_stride * 5), zero),
            load_row4_u8(src.add(src_stride * 6), zero),
            load_row4_u8(src.add(src_stride * 7), zero),
            load_row4_u8(src.add(src_stride * 8), zero),
            load_row4_u8(src.add(src_stride * 9), zero),
            load_row4_u8(src.add(src_stride * 10), zero),
            load_row4_u8(src.add(src_stride * 11), zero),
            load_row4_u8(src.add(src_stride * 12), zero),
          ];
          (p, a)
        } else {
          let (p0, p1, p2, p3, p4, p5, p6, p7) = transpose_8x4(
            load_row8_u8(rec, zero),
            load_row8_u8(rec.add(rec_stride), zero),
            load_row8_u8(rec.add(rec_stride * 2), zero),
            load_row8_u8(rec.add(rec_stride * 3), zero),
          );
          let (_, _, p8, p9, p10, p11, p12, p13) = transpose_8x4(
            load_row8_u8(rec.add(6), zero),
            load_row8_u8(rec.add(rec_stride + 6), zero),
            load_row8_u8(rec.add(rec_stride * 2 + 6), zero),
            load_row8_u8(rec.add(rec_stride * 3 + 6), zero),
          );
          let (_, a0, a1, a2, a3, a4, a5, a6) = transpose_8x4(
            load_row8_u8(src, zero),
            load_row8_u8(src.add(src_stride), zero),
            load_row8_u8(src.add(src_stride * 2), zero),
            load_row8_u8(src.add(src_stride * 3), zero),
          );
          let (_, _, a7, a8, a9, a10, a11, _) = transpose_8x4(
            load_row8_u8(src.add(6), zero),
            load_row8_u8(src.add(src_stride + 6), zero),
            load_row8_u8(src.add(src_stride * 2 + 6), zero),
            load_row8_u8(src.add(src_stride * 3 + 6), zero),
          );
          (
            [p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13],
            [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11],
          )
        };
        sse_size14_core::<true>(p, a, tally, bd - 8);
      }

      #[target_feature(enable = $feat)]
      pub unsafe fn sse_size14_u16(
        rec: *const u16, rec_stride: usize, src: *const u16,
        src_stride: usize, tally: &mut [i64; MAX_LOOP_FILTER + 2],
        horizontal_p: bool, bd: usize,
      ) {
        let (p, a) = if horizontal_p {
          let p = [
            load_row4_u16(rec),
            load_row4_u16(rec.add(rec_stride)),
            load_row4_u16(rec.add(rec_stride * 2)),
            load_row4_u16(rec.add(rec_stride * 3)),
            load_row4_u16(rec.add(rec_stride * 4)),
            load_row4_u16(rec.add(rec_stride * 5)),
            load_row4_u16(rec.add(rec_stride * 6)),
            load_row4_u16(rec.add(rec_stride * 7)),
            load_row4_u16(rec.add(rec_stride * 8)),
            load_row4_u16(rec.add(rec_stride * 9)),
            load_row4_u16(rec.add(rec_stride * 10)),
            load_row4_u16(rec.add(rec_stride * 11)),
            load_row4_u16(rec.add(rec_stride * 12)),
            load_row4_u16(rec.add(rec_stride * 13)),
          ];
          let a = [
            load_row4_u16(src.add(src_stride)),
            load_row4_u16(src.add(src_stride * 2)),
            load_row4_u16(src.add(src_stride * 3)),
            load_row4_u16(src.add(src_stride * 4)),
            load_row4_u16(src.add(src_stride * 5)),
            load_row4_u16(src.add(src_stride * 6)),
            load_row4_u16(src.add(src_stride * 7)),
            load_row4_u16(src.add(src_stride * 8)),
            load_row4_u16(src.add(src_stride * 9)),
            load_row4_u16(src.add(src_stride * 10)),
            load_row4_u16(src.add(src_stride * 11)),
            load_row4_u16(src.add(src_stride * 12)),
          ];
          (p, a)
        } else {
          let (p0, p1, p2, p3, p4, p5, p6, p7) = transpose_8x4(
            load_row8_u16(rec),
            load_row8_u16(rec.add(rec_stride)),
            load_row8_u16(rec.add(rec_stride * 2)),
            load_row8_u16(rec.add(rec_stride * 3)),
          );
          let (_, _, p8, p9, p10, p11, p12, p13) = transpose_8x4(
            load_row8_u16(rec.add(6)),
            load_row8_u16(rec.add(rec_stride + 6)),
            load_row8_u16(rec.add(rec_stride * 2 + 6)),
            load_row8_u16(rec.add(rec_stride * 3 + 6)),
          );
          let (_, a0, a1, a2, a3, a4, a5, a6) = transpose_8x4(
            load_row8_u16(src),
            load_row8_u16(src.add(src_stride)),
            load_row8_u16(src.add(src_stride * 2)),
            load_row8_u16(src.add(src_stride * 3)),
          );
          let (_, _, a7, a8, a9, a10, a11, _) = transpose_8x4(
            load_row8_u16(src.add(6)),
            load_row8_u16(src.add(src_stride + 6)),
            load_row8_u16(src.add(src_stride * 2 + 6)),
            load_row8_u16(src.add(src_stride * 3 + 6)),
          );
          (
            [p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13],
            [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11],
          )
        };
        sse_size14_core::<false>(p, a, tally, bd - 8);
      }
    }
  };
  (@abs sse2, $a:expr, $b:expr) => {
    _mm_sub_epi16(_mm_max_epi16($a, $b), _mm_min_epi16($a, $b))
  };
  (@abs ssse3, $a:expr, $b:expr) => {
    _mm_abs_epi16(_mm_sub_epi16($a, $b))
  };
  (@sel sse2, $m:expr, $t:expr, $f:expr) => {
    _mm_or_si128(_mm_and_si128($m, $t), _mm_andnot_si128($m, $f))
  };
  (@sel sse41, $m:expr, $t:expr, $f:expr) => {
    _mm_blendv_epi8($f, $t, $m)
  };
}

define_deblock_isa!(impl_sse2, "sse2", sse2, sse2);
define_deblock_isa!(impl_avx2, "avx2", ssse3, sse41);
