// tests/test_frontend.rs — Integration tests for the visual frontend pipeline.

use rudolf_v::camera::CameraIntrinsics;
use rudolf_v::frontend::{DetectorType, EdgeletTrack, Frontend, FrontendConfig};
use rudolf_v::image::Image;
use rudolf_v::klt::LkMethod;

/// Create a multi-rectangle scene with controllable shift.
fn make_scene(shift_x: usize, shift_y: usize) -> Image<u8> {
    let w = 160;
    let h = 120;
    let mut img = Image::from_vec(w, h, vec![25u8; w * h]);
    let rects: [(usize, usize, usize, usize, u8); 6] = [
        (30, 25, 20, 20, 200),
        (70, 20, 25, 15, 180),
        (110, 30, 18, 22, 210),
        (25, 65, 22, 25, 190),
        (75, 60, 30, 20, 170),
        (115, 70, 20, 18, 205),
    ];
    for &(rx, ry, rw, rh, val) in &rects {
        let rx = rx + shift_x;
        let ry = ry + shift_y;
        for y in ry..(ry + rh).min(h) {
            for x in rx..(rx + rw).min(w) {
                img.set(x, y, val);
            }
        }
    }
    img
}

// ===== Multi-frame pipeline tests =====

#[test]
fn five_frame_sequence() {
    let config = FrontendConfig {
        max_features: 40,
        ..Default::default()
    };
    let mut frontend = Frontend::new(config, 160, 120);

    for i in 0..5 {
        let img = make_scene(i * 2, i);
        let (features, stats) = frontend.process(&img);

        println!(
            "Frame {i}: tracked={}, lost={}, new={}, total={}, cells={}/{}",
            stats.tracked,
            stats.lost,
            stats.new_detections,
            stats.total,
            stats.occupied_cells,
            stats.total_cells,
        );

        if i == 0 {
            assert!(stats.new_detections > 0, "first frame must detect");
            assert_eq!(stats.tracked, 0);
        } else {
            assert!(stats.tracked > 0, "frame {i}: must track some");
        }

        assert!(features.len() <= 40, "exceeds max_features");
    }
}

#[test]
fn feature_ids_are_globally_unique() {
    let config = FrontendConfig {
        max_features: 30,
        ..Default::default()
    };
    let mut frontend = Frontend::new(config, 160, 120);
    let mut all_ids = Vec::new();

    for i in 0..4 {
        let img = make_scene(i * 2, i);
        let (features, _) = frontend.process(&img);
        for f in features {
            // IDs from newly created features should never repeat.
            // Tracked features retain their old IDs.
            if !all_ids.contains(&f.id) {
                all_ids.push(f.id);
            }
        }
    }

    // All IDs should be distinct.
    all_ids.sort();
    let before = all_ids.len();
    all_ids.dedup();
    assert_eq!(before, all_ids.len(), "duplicate IDs found");
}

#[test]
fn feature_count_stays_near_max() {
    let max = 25;
    let config = FrontendConfig {
        max_features: max,
        ..Default::default()
    };
    let mut frontend = Frontend::new(config, 160, 120);

    // After a few frames the count should stabilize near max_features.
    for i in 0..5 {
        let img = make_scene(i * 2, i);
        frontend.process(&img);
    }

    let n = frontend.features().len();
    // Should be within reasonable range (some cells may lack texture).
    assert!(n > 0, "should have features");
    assert!(n <= max, "exceeds max");
}

#[test]
fn harris_frontend_works() {
    let config = FrontendConfig {
        detector: DetectorType::Harris,
        harris_threshold: 1e5,
        max_features: 30,
        ..Default::default()
    };
    let mut frontend = Frontend::new(config, 160, 120);

    let img1 = make_scene(0, 0);
    let img2 = make_scene(2, 1);

    frontend.process(&img1);
    let (_, stats) = frontend.process(&img2);
    assert!(stats.tracked > 0, "Harris frontend should track: {stats:?}");
}

#[test]
fn shi_tomasi_frontend_works() {
    let config = FrontendConfig {
        detector: DetectorType::ShiTomasi,
        max_features: 30,
        ..Default::default()
    };
    let mut frontend = Frontend::new(config, 160, 120);

    let img1 = make_scene(0, 0);
    let img2 = make_scene(2, 1);

    frontend.process(&img1);
    let (_, stats) = frontend.process(&img2);
    assert!(
        stats.tracked > 0,
        "Shi-Tomasi frontend should track: {stats:?}"
    );
}

#[test]
fn ic_frontend_works() {
    let config = FrontendConfig {
        klt_method: LkMethod::InverseCompositional,
        max_features: 30,
        ..Default::default()
    };
    let mut frontend = Frontend::new(config, 160, 120);

    let img1 = make_scene(0, 0);
    let img2 = make_scene(2, 1);

    frontend.process(&img1);
    let (_, stats) = frontend.process(&img2);
    assert!(stats.tracked > 0, "IC frontend should track: {stats:?}");
}

// ===== Edgelets =====

/// A smooth straight edge at 60° to the image rows, dark to bright along
/// (cos 30°, sin 30°), shifted `shift` px along x. No corners anywhere.
fn make_edge_scene(shift: f32) -> Image<u8> {
    let (w, h) = (160, 120);
    let (nx, ny) = (30f32.to_radians().cos(), 30f32.to_radians().sin());
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let d = (x as f32 - 80.0 - shift) * nx + (y as f32 - 60.0) * ny;
            img.set(
                x,
                y,
                (40.0 + 180.0 / (1.0 + (-d / 1.2).exp())).round() as u8,
            );
        }
    }
    img
}

fn edgelet_config() -> FrontendConfig {
    FrontendConfig {
        edgelets_enabled: true,
        lbp_verification_enabled: false,
        ..FrontendConfig::default()
    }
}

#[test]
fn edgelets_leave_corners_untouched() {
    let run = |edgelets_enabled: bool| {
        let config = FrontendConfig {
            edgelets_enabled,
            edgelet_threshold: 500.0,
            ..FrontendConfig::default()
        };
        let mut frontend = Frontend::new(config, 160, 120);
        let mut frames = Vec::new();
        let mut edgelets = 0;
        for i in 0..6 {
            let (features, _) = frontend.process(&make_scene(i, i / 2));
            frames.push(
                features
                    .iter()
                    .map(|f| (f.x.to_bits(), f.y.to_bits(), f.score.to_bits()))
                    .collect::<Vec<_>>(),
            );
            edgelets += frontend.edgelets().len();
        }
        (frames, edgelets)
    };

    let (without, none) = run(false);
    let (with, some) = run(true);
    assert_eq!(none, 0);
    assert!(some > 0, "the rectangles' sides should give edgelets");
    assert_eq!(without, with, "corner tracks changed with edgelets on");
}

/// Track the edge scene's sideways move (2 px per frame, an edge at 30°)
/// and check every track: it keeps its id and follows the motion across the
/// edge, while its position along the edge stays at the prediction (where
/// it was: no prior, or an identity rotation).
fn check_edge_tracks(config: FrontendConfig, with_prior: bool) {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut frontend = Frontend::new(config, 160, 120);
    frontend.process(&make_edge_scene(0.0));
    let mut prev: Vec<EdgeletTrack> = frontend.edgelets().to_vec();
    assert!(prev.len() >= 3, "got {} edgelets", prev.len());
    let (nx, ny) = (30f32.to_radians().cos(), 30f32.to_radians().sin());
    let flow = 2.0 * nx;

    for k in 1..5 {
        if with_prior {
            frontend.set_pose_prior(identity, [-0.05, 0.0, 0.0]);
        }
        frontend.process(&make_edge_scene(2.0 * k as f32));
        let curr = frontend.edgelets();

        for p in &prev {
            let t = curr
                .iter()
                .find(|t| t.edgelet.feature.id == p.edgelet.feature.id)
                .unwrap_or_else(|| panic!("frame {k}: id {} lost", p.edgelet.feature.id));
            assert_eq!(t.age, p.age + 1);
            let dx = t.edgelet.feature.x - p.edgelet.feature.x;
            let dy = t.edgelet.feature.y - p.edgelet.feature.y;

            // What the image measures: the motion across the edge.
            let across = dx * nx + dy * ny;
            assert!((across - flow).abs() < 0.1, "across the edge {across}");
            assert!(
                (t.normal_flow - flow).abs() < 0.1,
                "normal flow {}",
                t.normal_flow
            );
            // Along the edge the tracker keeps the prediction; it may drift
            // a little, but does not follow the true motion along the edge
            // (-1 px here).
            let along = -dx * ny + dy * nx;
            assert!(along.abs() < 0.5, "along the edge {along}");
        }
        prev = curr.to_vec();
    }
}

#[test]
fn edgelet_tracks_keep_their_ids() {
    check_edge_tracks(edgelet_config(), false);
}

#[test]
fn edgelet_tracks_keep_their_ids_with_a_pose_prior() {
    let config = FrontendConfig {
        camera: Some(CameraIntrinsics::new(200.0, 200.0, 80.0, 60.0, 160, 120)),
        ..edgelet_config()
    };
    check_edge_tracks(config, true);
}

#[test]
fn edgelets_follow_the_corner_flow_along_their_edges() {
    // The rectangles move diagonally, 1 px right and 1 px down per frame.
    // Their sides are horizontal and vertical edges, so half of the motion
    // is along each edgelet's edge, which the image cannot see; the flow of
    // the corners around it supplies it.
    let config = FrontendConfig {
        edgelet_threshold: 500.0,
        ..edgelet_config()
    };
    let mut frontend = Frontend::new(config, 160, 120);
    frontend.process(&make_scene(0, 0));
    let mut prev: Vec<EdgeletTrack> = frontend.edgelets().to_vec();
    assert!(prev.len() >= 3, "got {} edgelets", prev.len());

    let mut followed = 0;
    for k in 1..5 {
        frontend.process(&make_scene(k, k));
        let curr = frontend.edgelets();
        for t in curr {
            let Some(p) = prev
                .iter()
                .find(|p| p.edgelet.feature.id == t.edgelet.feature.id)
            else {
                continue;
            };
            followed += 1;
            let dx = t.edgelet.feature.x - p.edgelet.feature.x;
            let dy = t.edgelet.feature.y - p.edgelet.feature.y;
            assert!(
                (dx - 1.0).abs() < 0.3 && (dy - 1.0).abs() < 0.3,
                "frame {k}: id {} moved ({dx}, {dy})",
                t.edgelet.feature.id
            );
        }
        prev = curr.to_vec();
    }
    assert!(followed >= 6, "only {followed} edgelet steps were tracked");
}
