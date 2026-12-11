// edgelet.rs — Edgelet detector and tracker.
//
// An edgelet is a point on an image edge together with the edge's normal.
// It extends Shi-Tomasi: the same structure tensor M = Σ w ∇I ∇Iᵀ, read the
// other way. Shi-Tomasi keeps pixels where the *smaller* eigenvalue is large,
// so the patch is constrained in both directions (a corner). An edgelet is a
// pixel where one eigenvalue dominates: a strong gradient along one direction
// (the normal, the major eigenvector) and almost none along the tangent.
//
// Such a point fixes motion along its normal only (the aperture problem), so
// 2D KLT on it is ill-conditioned along the tangent. The tracker solves for
// one scalar instead, the displacement along the normal, and leaves the
// tangential component at the prediction (zero without one). Edgelets add
// constraints where corners are scarce: corridors, man-made scenes, motion
// blur along one axis.
//
// Detection dataflow (steps 1-2 shared with Shi-Tomasi):
//   1. Sobel gradients: tensor products Ix², Iy², Ix·Iy
//   2. Separable blur of each product
//   3. Per pixel: eigenvalues λ₁ ≥ λ₂ and the major eigenvector n
//   4. Score λ₁ − λ₂; reject λ₂ > corner_ratio · λ₁ (a corner, Shi-Tomasi's
//      job) and scores at or below the threshold
//   5. Non-maximum suppression along n, as in Canny, with a parabolic fit
//      for the sub-pixel position of the edge across it
//   6. Orient n from dark to bright (the Sobel gradient's sign)
//
// Tracking is KLT with one change. The 1D Lucas-Kanade step along n is
// d += n · Σ (∇T·n)(T − I) / Σ (∇T·n)², which is P·b with b = Σ ∇T (T − I),
// the error vector KLT already accumulates, and P = n nᵀ / (nᵀ H n). With n
// the major eigenvector of the template Hessian H, P is H's rank-1
// pseudo-inverse n nᵀ / λ₁. So an edgelet is tracked by every KLT path (the
// SIMD and fixed-point ones, the GPU kernel) with H⁻¹ swapped for P, once
// per feature and level; the iteration loop is unchanged. See `TrackHint`.

use crate::fast::Feature;
use crate::image::{Image, interpolate_bilinear};
use crate::klt::{KltScratch, KltTracker, LkMethod, TrackHint, TrackStatus};
use crate::pyramid::Pyramid;
use crate::shi_tomasi::{
    blur_tensor_rows, compute_tensor_products, sobel_at_clamped, tensor_kernel,
};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// A point on an edge and the edge's unit normal.
#[derive(Debug, Clone)]
pub struct Edgelet {
    /// Position, score (λ₁ − λ₂ of the structure tensor), level and id, as
    /// for corners.
    pub feature: Feature,
    /// Unit normal, pointing from the dark side of the edge to the bright.
    pub nx: f32,
    pub ny: f32,
}

/// An edgelet after one frame-to-frame tracking pass.
#[derive(Debug, Clone)]
pub struct TrackedEdgelet {
    /// The edgelet at its new position, with its normal re-estimated there
    /// when `EdgeletTracker::refresh_normal` is set.
    pub edgelet: Edgelet,
    pub status: TrackStatus,
    /// Final mean absolute level-0 patch error. Lower is better.
    pub residual: f32,
    /// The displacement along the (old) normal, in level-0 pixels: the part
    /// of the motion the image measured.
    pub normal_flow: f32,
}

// ---------------------------------------------------------------------------
// Detector
// ---------------------------------------------------------------------------

/// Edgelet detector: the Shi-Tomasi structure tensor, keeping edges instead
/// of corners.
pub struct EdgeletDetector {
    /// Minimum accepted score λ₁ − λ₂. A numerical floor, like Shi-Tomasi's;
    /// `best_per_cell` or the caller's own selection decides what is kept.
    pub threshold: f32,
    /// Half-size of the Gaussian window used for the structure tensor.
    /// block_size=1 -> 3x3 window, block_size=2 -> 5x5 window.
    pub block_size: usize,
    /// Largest accepted λ₂ / λ₁. Above it the patch is constrained in both
    /// directions: a corner, not an edge.
    pub corner_ratio: f32,
}

impl EdgeletDetector {
    pub fn new(threshold: f32, block_size: usize) -> Self {
        EdgeletDetector {
            threshold,
            block_size,
            corner_ratio: 0.1,
        }
    }

    pub fn with_corner_ratio(mut self, corner_ratio: f32) -> Self {
        self.corner_ratio = corner_ratio;
        self
    }

    /// The dense edge response: λ₁ − λ₂, zero where the corner gate rejects
    /// the pixel. Before non-maximum suppression.
    pub fn edge_response(&self, image: &Image<u8>) -> Image<f32> {
        let mut scratch = EdgeletScratch::new(image.width(), image.height());
        scratch.compute_response(image, self.block_size, self.corner_ratio);
        Image::from_vec(image.width(), image.height(), scratch.response)
    }

    pub fn detect(&self, image: &Image<u8>) -> Vec<Edgelet> {
        let mut scratch = EdgeletScratch::new(image.width(), image.height());
        self.detect_at_level_with_scratch(image, 0, &mut scratch)
    }

    pub fn detect_at_level(&self, image: &Image<u8>, level: usize) -> Vec<Edgelet> {
        let mut scratch = EdgeletScratch::new(image.width(), image.height());
        self.detect_at_level_with_scratch(image, level, &mut scratch)
    }

    pub fn detect_with_scratch(
        &self,
        image: &Image<u8>,
        scratch: &mut EdgeletScratch,
    ) -> Vec<Edgelet> {
        self.detect_at_level_with_scratch(image, 0, scratch)
    }

    /// Edgelets sorted by score, best first.
    pub fn detect_at_level_with_scratch(
        &self,
        image: &Image<u8>,
        level: usize,
        scratch: &mut EdgeletScratch,
    ) -> Vec<Edgelet> {
        let w = image.width();
        let h = image.height();

        let border = self.block_size + 2;
        if w <= 2 * border || h <= 2 * border {
            return Vec::new();
        }

        scratch.compute_response(image, self.block_size, self.corner_ratio);
        let response = &scratch.response;
        let src = image.as_slice();
        let stride = image.stride();

        let mut edgelets = Vec::new();
        for y in border..(h - border) {
            for x in border..(w - border) {
                let idx = y * w + x;
                let score = response[idx];
                if score <= self.threshold {
                    continue;
                }

                // Suppress across the edge: compare with the neighbours one
                // step along the normal, rounded to the 8-neighbourhood. The
                // asymmetric test keeps one pixel of a two-pixel plateau.
                let mut nx = scratch.nx[idx];
                let mut ny = scratch.ny[idx];
                let ox = nx.round() as isize;
                let oy = ny.round() as isize;
                let minus = response[(y as isize - oy) as usize * w + (x as isize - ox) as usize];
                let plus = response[(y as isize + oy) as usize * w + (x as isize + ox) as usize];
                if !(score > minus && score >= plus) {
                    continue;
                }

                // Vertex of the parabola through the three, in steps.
                let denom = minus - 2.0 * score + plus;
                let offset = if denom < 0.0 {
                    (0.5 * (minus - plus) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };

                let (gx, gy) = sobel_at_clamped(src, stride, w, h, x, y);
                if gx * nx + gy * ny < 0.0 {
                    nx = -nx;
                    ny = -ny;
                }

                edgelets.push(Edgelet {
                    feature: Feature {
                        x: x as f32 + offset * ox as f32,
                        y: y as f32 + offset * oy as f32,
                        score,
                        level,
                        id: 0,
                        descriptor: 0,
                    },
                    nx,
                    ny,
                });
            }
        }

        edgelets.sort_by(|a, b| {
            b.feature
                .score
                .total_cmp(&a.feature.score)
                .then_with(|| a.feature.y.total_cmp(&b.feature.y))
                .then_with(|| a.feature.x.total_cmp(&b.feature.x))
        });
        edgelets
    }
}

/// Keep the best-scoring edgelet in each `cell_size` grid cell. Every pixel
/// along an edge is a detection; this spreads them out, as `OccupancyNms`
/// does for corners.
pub fn best_per_cell(
    edgelets: &[Edgelet],
    cell_size: usize,
    img_w: usize,
    img_h: usize,
) -> Vec<Edgelet> {
    let cell = cell_size.max(1);
    let cols = img_w.div_ceil(cell);
    let rows = img_h.div_ceil(cell);
    let mut best: Vec<Option<usize>> = vec![None; cols * rows];

    for (i, e) in edgelets.iter().enumerate() {
        let cx = (e.feature.x.max(0.0) as usize / cell).min(cols - 1);
        let cy = (e.feature.y.max(0.0) as usize / cell).min(rows - 1);
        let slot = &mut best[cy * cols + cx];
        match slot {
            Some(j) if edgelets[*j].feature.score >= e.feature.score => {}
            _ => *slot = Some(i),
        }
    }

    best.iter()
        .flatten()
        .map(|&i| edgelets[i].clone())
        .collect()
}

/// Pre-allocated buffers for edgelet detection, sized to the image.
pub struct EdgeletScratch {
    width: usize,
    height: usize,
    ix2: Vec<f32>,
    iy2: Vec<f32>,
    ixiy: Vec<f32>,
    tmp_xx: Vec<f32>,
    tmp_yy: Vec<f32>,
    tmp_xy: Vec<f32>,
    response: Vec<f32>,
    nx: Vec<f32>,
    ny: Vec<f32>,
}

impl EdgeletScratch {
    pub fn new(width: usize, height: usize) -> Self {
        let len = width * height;
        EdgeletScratch {
            width,
            height,
            ix2: vec![0.0; len],
            iy2: vec![0.0; len],
            ixiy: vec![0.0; len],
            tmp_xx: vec![0.0; len],
            tmp_yy: vec![0.0; len],
            tmp_xy: vec![0.0; len],
            response: vec![0.0; len],
            nx: vec![0.0; len],
            ny: vec![0.0; len],
        }
    }

    fn ensure_size(&mut self, width: usize, height: usize) {
        if self.width == width && self.height == height {
            return;
        }
        let len = width * height;
        self.width = width;
        self.height = height;
        for buf in [
            &mut self.ix2,
            &mut self.iy2,
            &mut self.ixiy,
            &mut self.tmp_xx,
            &mut self.tmp_yy,
            &mut self.tmp_xy,
            &mut self.response,
            &mut self.nx,
            &mut self.ny,
        ] {
            buf.resize(len, 0.0);
        }
    }

    fn compute_response(&mut self, image: &Image<u8>, block_size: usize, corner_ratio: f32) {
        let w = image.width();
        let h = image.height();
        self.ensure_size(w, h);
        if w == 0 || h == 0 {
            return;
        }

        let kernel = tensor_kernel(block_size);
        compute_tensor_products(image, &mut self.ix2, &mut self.iy2, &mut self.ixiy);
        blur_tensor_rows(
            w,
            h,
            &kernel,
            &self.ix2,
            &self.iy2,
            &self.ixiy,
            &mut self.tmp_xx,
            &mut self.tmp_yy,
            &mut self.tmp_xy,
        );

        let (tmp_xx, tmp_yy, tmp_xy) = (&self.tmp_xx, &self.tmp_yy, &self.tmp_xy);
        let score_row = |y: usize, resp: &mut [f32], nx: &mut [f32], ny: &mut [f32]| {
            blur_tensor_cols_edge_row(
                w,
                h,
                y,
                &kernel,
                tmp_xx,
                tmp_yy,
                tmp_xy,
                corner_ratio,
                resp,
                nx,
                ny,
            );
        };

        #[cfg(feature = "parallel")]
        self.response
            .par_chunks_mut(w)
            .zip(self.nx.par_chunks_mut(w))
            .zip(self.ny.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, ((resp, nx), ny))| score_row(y, resp, nx, ny));

        #[cfg(not(feature = "parallel"))]
        for (y, ((resp, nx), ny)) in self
            .response
            .chunks_mut(w)
            .zip(self.nx.chunks_mut(w))
            .zip(self.ny.chunks_mut(w))
            .enumerate()
        {
            score_row(y, resp, nx, ny);
        }
    }
}

/// Column pass of the tensor blur for one row, then the edge score and
/// normal of each pixel.
fn blur_tensor_cols_edge_row(
    w: usize,
    h: usize,
    y: usize,
    kernel: &[f32],
    tmp_xx: &[f32],
    tmp_yy: &[f32],
    tmp_xy: &[f32],
    corner_ratio: f32,
    response: &mut [f32],
    nx: &mut [f32],
    ny: &mut [f32],
) {
    let half = kernel.len() / 2;
    for x in 0..w {
        let mut xx = 0.0;
        let mut yy = 0.0;
        let mut xy = 0.0;
        for (ki, &kv) in kernel.iter().enumerate() {
            let sy = ((y as isize) + (ki as isize) - (half as isize)).clamp(0, (h - 1) as isize)
                as usize;
            let idx = sy * w + x;
            xx += tmp_xx[idx] * kv;
            yy += tmp_yy[idx] * kv;
            xy += tmp_xy[idx] * kv;
        }
        let (l1, l2, ex, ey) = eigen_2x2(xx, yy, xy);
        response[x] = if l2 > corner_ratio * l1 { 0.0 } else { l1 - l2 };
        nx[x] = ex;
        ny[x] = ey;
    }
}

/// Eigenvalues λ₁ ≥ λ₂ of [[a, c], [c, b]] and the unit eigenvector of λ₁.
/// The eigenvector is (1, 0) for an isotropic tensor.
#[inline]
pub(crate) fn eigen_2x2(a: f32, b: f32, c: f32) -> (f32, f32, f32, f32) {
    let trace = a + b;
    let diff = a - b;
    let discr = (diff * diff + 4.0 * c * c).max(0.0).sqrt();
    let l1 = 0.5 * (trace + discr);
    let l2 = 0.5 * (trace - discr);

    // Both rows of (M − λ₂ I) span the major eigenvector; take the longer
    // for accuracy.
    let (u, v) = if a - l2 >= b - l2 {
        (a - l2, c)
    } else {
        (c, b - l2)
    };
    let norm = (u * u + v * v).sqrt();
    if norm > 0.0 {
        (l1, l2, u / norm, v / norm)
    } else {
        (l1, l2, 1.0, 0.0)
    }
}

// ---------------------------------------------------------------------------
// Tracker
// ---------------------------------------------------------------------------

/// Pyramidal edgelet tracker: `KltTracker` with the edgelet hint, which
/// steps along the edge normal only, plus the normal's upkeep.
pub struct EdgeletTracker {
    /// The underlying tracker; any `LkMethod` works.
    pub klt: KltTracker,
    /// Re-estimate the normal at the tracked position (level 0 of the
    /// current frame), so the edgelet follows a rotating edge.
    pub refresh_normal: bool,
}

impl EdgeletTracker {
    pub fn new(window_size: usize, max_iterations: usize, epsilon: f32, max_levels: usize) -> Self {
        EdgeletTracker {
            klt: KltTracker::with_method(
                window_size,
                max_iterations,
                epsilon,
                max_levels,
                LkMethod::InverseCompositional,
            )
            .with_residual(true),
            refresh_normal: true,
        }
    }

    pub fn with_method(mut self, method: LkMethod) -> Self {
        self.klt.method = method;
        self
    }

    pub fn with_refresh_normal(mut self, refresh_normal: bool) -> Self {
        self.refresh_normal = refresh_normal;
        self
    }

    /// Track with no motion prior: each edgelet moves along its normal only.
    pub fn track(
        &self,
        prev_pyramid: &Pyramid,
        curr_pyramid: &Pyramid,
        edgelets: &[Edgelet],
    ) -> Vec<TrackedEdgelet> {
        let mut results = Vec::with_capacity(edgelets.len());
        self.track_into(prev_pyramid, curr_pyramid, edgelets, None, &mut results);
        results
    }

    /// Track from predicted level-0 positions in the current frame (from a
    /// pose and depth, or an IMU rotation). The image corrects each
    /// prediction along the normal; the tangential component, which the
    /// image cannot observe, stays as predicted.
    pub fn track_with_predictions(
        &self,
        prev_pyramid: &Pyramid,
        curr_pyramid: &Pyramid,
        edgelets: &[Edgelet],
        predictions: &[(f32, f32)],
    ) -> Vec<TrackedEdgelet> {
        let mut results = Vec::with_capacity(edgelets.len());
        self.track_into(
            prev_pyramid,
            curr_pyramid,
            edgelets,
            Some(predictions),
            &mut results,
        );
        results
    }

    pub fn track_into(
        &self,
        prev_pyramid: &Pyramid,
        curr_pyramid: &Pyramid,
        edgelets: &[Edgelet],
        predictions: Option<&[(f32, f32)]>,
        results: &mut Vec<TrackedEdgelet>,
    ) {
        if let Some(p) = predictions {
            assert_eq!(
                p.len(),
                edgelets.len(),
                "one prediction per edgelet is needed"
            );
        }

        let features: Vec<Feature> = edgelets.iter().map(|e| e.feature.clone()).collect();
        let hints: Vec<TrackHint> = (0..edgelets.len())
            .map(|i| TrackHint {
                edgelet: true,
                prediction: predictions.map(|p| p[i]),
            })
            .collect();
        let mut tracked = Vec::with_capacity(edgelets.len());
        let mut scratch = KltScratch::new(self.klt.window_size);
        self.klt.track_into_with_hints(
            prev_pyramid,
            curr_pyramid,
            &features,
            Some(&hints),
            &mut tracked,
            &mut scratch,
        );

        let curr0 = &curr_pyramid.levels[0];
        results.clear();
        results.extend(edgelets.iter().zip(tracked).map(|(e, t)| {
            let (nx, ny) = (e.nx, e.ny);
            let normal_flow = (t.feature.x - e.feature.x) * nx + (t.feature.y - e.feature.y) * ny;
            let (nx, ny) = if self.refresh_normal && t.status == TrackStatus::Tracked {
                patch_normal(curr0, t.feature.x, t.feature.y, self.klt.window_size)
                    .map(|(ex, ey)| {
                        if ex * nx + ey * ny < 0.0 {
                            (-ex, -ey)
                        } else {
                            (ex, ey)
                        }
                    })
                    .unwrap_or((nx, ny))
            } else {
                (nx, ny)
            };
            TrackedEdgelet {
                edgelet: Edgelet {
                    feature: t.feature,
                    nx,
                    ny,
                },
                status: t.status,
                residual: t.residual,
                normal_flow,
            }
        }));
    }
}

/// The major eigenvector of the structure tensor over a patch, or None when
/// the patch is flat.
fn patch_normal(img: &Image<f32>, cx: f32, cy: f32, window_size: usize) -> Option<(f32, f32)> {
    let half = window_size as isize;
    let (mut xx, mut yy, mut xy) = (0.0f32, 0.0f32, 0.0f32);
    for py in -half..=half {
        for px in -half..=half {
            let x = cx + px as f32;
            let y = cy + py as f32;
            let gx = 0.5
                * (interpolate_bilinear(img, x + 1.0, y) - interpolate_bilinear(img, x - 1.0, y));
            let gy = 0.5
                * (interpolate_bilinear(img, x, y + 1.0) - interpolate_bilinear(img, x, y - 1.0));
            xx += gx * gx;
            yy += gy * gy;
            xy += gx * gy;
        }
    }
    let (l1, _, ex, ey) = eigen_2x2(xx, yy, xy);
    (l1 > 1e-6).then_some((ex, ey))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_axis_aligned_and_diagonal() {
        let (l1, l2, ex, ey) = eigen_2x2(4.0, 1.0, 0.0);
        assert!((l1 - 4.0).abs() < 1e-6 && (l2 - 1.0).abs() < 1e-6);
        assert!((ex.abs() - 1.0).abs() < 1e-6 && ey.abs() < 1e-6);

        let (_, _, ex, ey) = eigen_2x2(1.0, 4.0, 0.0);
        assert!(ex.abs() < 1e-6 && (ey.abs() - 1.0).abs() < 1e-6);

        // [[1, 1], [1, 1]]: λ = 2 along (1, 1)/√2, 0 along (1, −1)/√2.
        let (l1, l2, ex, ey) = eigen_2x2(1.0, 1.0, 1.0);
        assert!((l1 - 2.0).abs() < 1e-6 && l2.abs() < 1e-6);
        assert!((ex * ey - 0.5).abs() < 1e-6);
    }
}
