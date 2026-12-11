// tests/test_edgelet.rs — Integration tests for edgelet detection and tracking.

use rudolf_v::edgelet::{Edgelet, EdgeletDetector, EdgeletTracker, best_per_cell};
use rudolf_v::fast::Feature;
use rudolf_v::image::Image;
use rudolf_v::klt::{LkMethod, TrackStatus};
use rudolf_v::pyramid::{Pyramid, PyramidScratch};

const SIZE: usize = 120;

/// A smooth straight edge, dark to bright along the unit normal (nx, ny),
/// through the point (cx, cy). Sub-pixel positions render exactly.
fn make_edge(nx: f32, ny: f32, cx: f32, cy: f32) -> Image<u8> {
    let mut img = Image::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let d = (x as f32 - cx) * nx + (y as f32 - cy) * ny;
            let v = 40.0 + 180.0 / (1.0 + (-d / 1.2).exp());
            img.set(x, y, v.round() as u8);
        }
    }
    img
}

/// Edgelets near the image centre, away from the border.
fn central_edgelets(img: &Image<u8>) -> Vec<Edgelet> {
    let det = EdgeletDetector::new(1e4, 2);
    let edgelets = det.detect(img);
    best_per_cell(&edgelets, 10, SIZE, SIZE)
        .into_iter()
        .filter(|e| (e.feature.x - 60.0).abs() < 25.0 && (e.feature.y - 60.0).abs() < 25.0)
        .collect()
}

#[test]
fn vertical_edge_position_and_normal() {
    let img = make_edge(1.0, 0.0, 59.5, 0.0);
    let edgelets = central_edgelets(&img);
    assert!(edgelets.len() >= 3, "got {} edgelets", edgelets.len());
    for e in &edgelets {
        assert!(
            (e.feature.x - 59.5).abs() < 0.3,
            "edgelet at x = {}, edge at 59.5",
            e.feature.x
        );
        // Dark on the left, bright on the right: the normal points +x.
        assert!(
            e.nx > 0.99 && e.ny.abs() < 0.05,
            "normal ({}, {})",
            e.nx,
            e.ny
        );
    }
}

#[test]
fn diagonal_edge_normal() {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let img = make_edge(-s, s, 60.0, 60.0);
    let edgelets = central_edgelets(&img);
    assert!(!edgelets.is_empty());
    for e in &edgelets {
        assert!(
            (e.nx + s).abs() < 0.05 && (e.ny - s).abs() < 0.05,
            "normal ({}, {})",
            e.nx,
            e.ny
        );
        let dist = (e.feature.x - 60.0) * -s + (e.feature.y - 60.0) * s;
        assert!(dist.abs() < 0.5, "edgelet {dist} px off the edge");
    }
}

#[test]
fn corners_are_not_edgelets() {
    // A bright square: its sides are edges, its corners are not.
    let mut img = Image::from_vec(SIZE, SIZE, vec![30u8; SIZE * SIZE]);
    for y in 40..80 {
        for x in 40..80 {
            img.set(x, y, 220);
        }
    }
    let edgelets = EdgeletDetector::new(1e4, 2).detect(&img);
    assert!(edgelets.len() > 20, "the sides should give edgelets");

    let corners = [(39.5, 39.5), (79.5, 39.5), (39.5, 79.5), (79.5, 79.5)];
    for e in &edgelets {
        for (cx, cy) in corners {
            let d = ((e.feature.x - cx).powi(2) + (e.feature.y - cy).powi(2)).sqrt();
            assert!(
                d > 2.0,
                "edgelet at ({}, {}) on a corner",
                e.feature.x,
                e.feature.y
            );
        }
    }
}

#[test]
fn tracks_normal_motion_subpixel() {
    let img1 = make_edge(1.0, 0.0, 59.5, 0.0);
    let img2 = make_edge(1.0, 0.0, 61.8, 0.0);
    let pyr1 = Pyramid::build(&img1, 3, 1.0);
    let pyr2 = Pyramid::build(&img2, 3, 1.0);

    let edgelets = central_edgelets(&img1);
    let tracker = EdgeletTracker::new(7, 30, 0.01, 3);
    let results = tracker.track(&pyr1, &pyr2, &edgelets);

    for (e, r) in edgelets.iter().zip(&results) {
        assert_eq!(r.status, TrackStatus::Tracked);
        assert!(
            (r.normal_flow - 2.3).abs() < 0.1,
            "normal flow {}",
            r.normal_flow
        );
        let p = &r.edgelet.feature;
        assert!(
            (p.x - e.feature.x - 2.3).abs() < 0.1,
            "dx {}",
            p.x - e.feature.x
        );
        // No prior: nothing moves along the edge.
        assert!((p.y - e.feature.y).abs() < 1e-4);
    }
}

#[test]
fn tracks_diagonal_edge_along_its_normal() {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let img1 = make_edge(s, s, 60.0, 60.0);
    // The image moves 3 px right: 3·cos 45° along the normal.
    let img2 = make_edge(s, s, 63.0, 60.0);
    let pyr1 = Pyramid::build(&img1, 3, 1.0);
    let pyr2 = Pyramid::build(&img2, 3, 1.0);

    let edgelets = central_edgelets(&img1);
    assert!(!edgelets.is_empty());
    let results = EdgeletTracker::new(7, 30, 0.01, 3).track(&pyr1, &pyr2, &edgelets);

    for (e, r) in edgelets.iter().zip(&results) {
        assert_eq!(r.status, TrackStatus::Tracked);
        assert!(
            (r.normal_flow - 3.0 * s).abs() < 0.1,
            "normal flow {}",
            r.normal_flow
        );
        let p = &r.edgelet.feature;
        let along = (p.x - e.feature.x) * e.nx + (p.y - e.feature.y) * e.ny;
        let across = (p.x - e.feature.x) * -e.ny + (p.y - e.feature.y) * e.nx;
        assert!(
            (along - 3.0 * s).abs() < 0.1,
            "moved {along} along the normal"
        );
        assert!(across.abs() < 1e-3, "moved {across} along the edge");
        assert!(r.residual < 2.0, "residual {}", r.residual);
    }
}

#[test]
fn prediction_keeps_tangential_and_corrects_normal() {
    let img1 = make_edge(1.0, 0.0, 59.5, 0.0);
    let img2 = make_edge(1.0, 0.0, 61.8, 0.0);
    let pyr1 = Pyramid::build(&img1, 3, 1.0);
    let pyr2 = Pyramid::build(&img2, 3, 1.0);

    let edgelets = central_edgelets(&img1);
    // A prediction 1 px off across the edge and 5 px along it.
    let predictions: Vec<(f32, f32)> = edgelets
        .iter()
        .map(|e| (e.feature.x + 3.3, e.feature.y + 5.0))
        .collect();
    let results = EdgeletTracker::new(7, 30, 0.01, 3).track_with_predictions(
        &pyr1,
        &pyr2,
        &edgelets,
        &predictions,
    );

    for (e, r) in edgelets.iter().zip(&results) {
        assert_eq!(r.status, TrackStatus::Tracked);
        let p = &r.edgelet.feature;
        assert!(
            (p.x - e.feature.x - 2.3).abs() < 0.1,
            "dx {}",
            p.x - e.feature.x
        );
        assert!(
            (p.y - e.feature.y - 5.0).abs() < 1e-3,
            "dy {}",
            p.y - e.feature.y
        );
    }
}

#[test]
fn normal_follows_a_rotating_edge() {
    let a = 10f32.to_radians();
    let img1 = make_edge(1.0, 0.0, 60.0, 60.0);
    let img2 = make_edge(a.cos(), a.sin(), 60.0, 60.0);
    let pyr1 = Pyramid::build(&img1, 3, 1.0);
    let pyr2 = Pyramid::build(&img2, 3, 1.0);

    let edgelets: Vec<_> = central_edgelets(&img1)
        .into_iter()
        .filter(|e| (e.feature.y - 60.0).abs() < 6.0)
        .collect();
    assert!(!edgelets.is_empty());
    let results = EdgeletTracker::new(7, 30, 0.01, 3).track(&pyr1, &pyr2, &edgelets);

    for r in &results {
        assert_eq!(r.status, TrackStatus::Tracked);
        let angle = r.edgelet.ny.atan2(r.edgelet.nx).to_degrees();
        assert!((angle - 10.0).abs() < 2.0, "normal at {angle}°");
    }
}

#[test]
fn flat_patch_is_lost() {
    let img = Image::from_vec(SIZE, SIZE, vec![100u8; SIZE * SIZE]);
    let pyr = Pyramid::build(&img, 3, 1.0);
    let edgelet = Edgelet {
        feature: Feature {
            x: 60.0,
            y: 60.0,
            score: 1.0,
            level: 0,
            id: 0,
            descriptor: 0,
        },
        nx: 1.0,
        ny: 0.0,
    };
    let results = EdgeletTracker::new(7, 30, 0.01, 3).track(&pyr, &pyr, &[edgelet]);
    assert_eq!(results[0].status, TrackStatus::Lost);
}

#[test]
fn every_inverse_compositional_path_tracks_edgelets() {
    // The edgelet step is a different H⁻¹ in each KLT path: check them all,
    // on f32 pyramids and on padded u8 ones (the SIMD and u8 fast paths).
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let img1 = make_edge(-s, s, 60.0, 60.0);
    let img2 = make_edge(-s, s, 55.9, 60.0); // −4.1 px in x: 2.9 px along n
    let reuse = |img: &Image<u8>| {
        let mut p = Pyramid::empty();
        p.set_pad_border(9);
        p.build_reuse(img, 3, &mut PyramidScratch::new(SIZE, SIZE, 1.0));
        p
    };

    let edgelets = central_edgelets(&img1);
    assert!(!edgelets.is_empty());
    let predictions: Vec<(f32, f32)> = edgelets
        .iter()
        .map(|e| (e.feature.x - 2.0, e.feature.y + 6.0))
        .collect();

    for method in [
        LkMethod::InverseCompositional,
        LkMethod::InverseCompositionalFixed,
    ] {
        for u8_pyramids in [false, true] {
            let (pyr1, pyr2) = if u8_pyramids {
                (reuse(&img1), reuse(&img2))
            } else {
                (Pyramid::build(&img1, 3, 1.0), Pyramid::build(&img2, 3, 1.0))
            };
            let tracker = EdgeletTracker::new(7, 30, 0.01, 3).with_method(method);
            let results = tracker.track_with_predictions(&pyr1, &pyr2, &edgelets, &predictions);

            for ((e, r), (px, py)) in edgelets.iter().zip(&results).zip(&predictions) {
                assert_eq!(
                    r.status,
                    TrackStatus::Tracked,
                    "{method:?} u8 {u8_pyramids}"
                );
                let p = &r.edgelet.feature;
                let flow = 4.1 * s;
                assert!(
                    (r.normal_flow - flow).abs() < 0.1,
                    "{method:?} u8 {u8_pyramids}: normal flow {}",
                    r.normal_flow
                );
                // Along the edge, the prediction stands.
                let tangent = (p.x - px) * -e.ny + (p.y - py) * e.nx;
                assert!(
                    tangent.abs() < 0.02,
                    "{method:?} u8 {u8_pyramids}: slid {tangent}"
                );
            }
        }
    }
}
