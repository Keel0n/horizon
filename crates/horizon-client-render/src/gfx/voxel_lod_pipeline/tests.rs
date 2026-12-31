use super::*;
use super::mask::*;
use super::uniforms::*;
    use horizon_voxel_lod::GpuBlockModel;

    fn validate_wgsl(name: &str, source: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name} failed to parse: {}", e.emit_to_string(source)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        let info = validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed validation: {e:?}"));

        // Enforce zero 64-bit integer usage across all backends.
        for (_, ty) in module.types.iter() {
            if let naga::TypeInner::Scalar(s) | naga::TypeInner::Vector { scalar: s, .. } = ty.inner
            {
                assert!(
                    !(matches!(s.kind, naga::ScalarKind::Sint | naga::ScalarKind::Uint)
                        && s.width == 8),
                    "{name} must not use 64-bit integers"
                );
            }
        }

        // Cross-check SPIR-V emission via naga.
        let mut spv = Vec::new();
        naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
            .map(|w| spv = w)
            .unwrap_or_else(|e| panic!("{name} failed SPIR-V emission: {e:?}"));
        assert!(!spv.is_empty(), "{name} emitted empty SPIR-V");
    }

    #[test]
    fn all_stage4_wgsl_shaders_validate() {
        validate_wgsl("voxel_lod_hiz.wgsl", HIZ_WGSL);
        validate_wgsl("voxel_lod_hiz_fallback.wgsl", HIZ_FALLBACK_WGSL);
        validate_wgsl("voxel_lod_cmdgen.wgsl", CMDGEN_WGSL);
        validate_wgsl("voxel_lod_ssao.wgsl", SSAO_WGSL);
        validate_wgsl("voxel_lod_ssao_filter.wgsl", SSAO_FILTER_WGSL);
        validate_wgsl("voxel_lod_draw.wgsl", DRAW_WGSL);
        validate_wgsl("voxel_lod_composite.wgsl", COMPOSITE_WGSL);
    }

    #[test]
    fn stage4_struct_sizes_match_wgsl() {
        assert_eq!(std::mem::size_of::<SectionMeta>(), 32);
        assert_eq!(std::mem::size_of::<GpuBlockModel>(), 64);
        assert_eq!(std::mem::size_of::<CmdGenUniforms>(), 144);
        assert_eq!(std::mem::size_of::<DrawStageUniforms>(), 160);
        assert_eq!(std::mem::size_of::<SsaoUniforms>(), 160);
        assert_eq!(std::mem::size_of::<CompositeUniforms>(), 240);
    }

    #[test]
    fn static_quad_index_pattern_matches_spec() {
        let indices = build_static_quad_indices(3);
        assert_eq!(
            indices,
            vec![0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7, 8, 9, 10, 10, 9, 11]
        );
        let max_indices = build_static_quad_indices(MAX_QUADS_PER_CMD);
        assert_eq!(max_indices.len(), MAX_QUADS_PER_CMD as usize * 6);
        assert_eq!(
            *max_indices.last().unwrap(),
            (MAX_QUADS_PER_CMD * 4 - 1) as u16
        );
    }

    #[test]
    fn quad_face_normals_are_outward_ccw() {
        let corner = |face: u32, cid: u32| -> [f32; 3] {
            let cu = ((cid >> 1) & 1) as f32;
            let cv = (cid & 1) as f32;
            match face {
                0 => [cu, 0.0, 1.0 - cv],       // -Y
                1 => [cu, 1.0, cv],             // +Y
                2 => [1.0 - cu, 1.0 - cv, 0.0], // -Z
                3 => [cu, 1.0 - cv, 1.0],       // +Z
                4 => [0.0, 1.0 - cv, cu],       // -X
                _ => [1.0, 1.0 - cv, 1.0 - cu], // +X
            }
        };
        let expected = [
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ];
        for (face, exp) in expected.iter().enumerate() {
            let p0 = corner(face as u32, 0);
            let p1 = corner(face as u32, 1);
            let p2 = corner(face as u32, 2);
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let dot = n[0] * exp[0] + n[1] * exp[1] + n[2] * exp[2];
            assert!(
                dot > 0.99,
                "face {face} winding is inverted: normal={n:?}, expected={exp:?}"
            );
        }
    }

    #[test]
    fn hiz_mip_count_clamps_to_seven() {
        assert_eq!(hiz_mip_count(1, 1), 1);
        assert_eq!(hiz_mip_count(1920, 1080), 7);
        assert_eq!(hiz_mip_count(64, 64), 7);
        assert_eq!(hiz_mip_count(16, 8), 5);
    }

    #[test]
    fn composite_inv_view_proj_xz_distance_and_depth_bias_safe_at_y10000() {
        // Finite Reverse-Z projection with far = 65536.0 (matching game.rs when voxel_lod is on).
        let proj = Mat4::perspective_rh(70.0_f32.to_radians(), 16.0 / 9.0, 65536.0, 0.05);
        // Camera looking straight down (-Y) from Y = 10000 toward terrain at Y = 70 (dy = -9930).
        let view = Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Y, Vec3::NEG_Z);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        let world_rel = Vec3::new(0.0, -9930.0, 0.0);
        let clip = view_proj * world_rel.extend(1.0);
        assert!(
            clip.w > 0.0 && clip.z > 0.0,
            "terrain at Y=10000 must not clip"
        );

        // Mirror the guarded bias in voxel_lod_draw.wgsl (`bias = -2e-6`).
        let biased_z = clip.z + (-2e-6_f32) * clip.w;
        let guarded_z = biased_z.max(clip.z * 0.99);
        let ndc_z = guarded_z / clip.w;
        assert!(
            ndc_z > 0.0,
            "guarded Reverse-Z depth must stay strictly positive: {ndc_z}"
        );

        // Reconstruct world_rel from NDC via inv_view_proj (matching voxel_lod_composite.wgsl).
        let ndc = glam::Vec4::new(clip.x / clip.w, clip.y / clip.w, ndc_z, 1.0);
        let recon_h = inv_view_proj * ndc;
        let recon = recon_h.truncate() / recon_h.w;
        let dist_xz = (recon.x * recon.x + recon.z * recon.z).sqrt();
        assert!(
            dist_xz < 1.0,
            "straight-down dist_xz must be near 0 (not ~9930): {dist_xz}"
        );

        // Also check max LOD distance (16384 blocks) stays strictly positive after guarded bias.
        let far_clip = view_proj * Vec3::new(0.0, -16384.0, 0.0).extend(1.0);
        let far_biased = far_clip.z + (-2e-6_f32) * far_clip.w;
        let far_guarded = far_biased.max(far_clip.z * 0.99);
        assert!(
            far_guarded / far_clip.w > 0.0,
            "16384-block depth must remain strictly positive"
        );
    }

    #[test]
    fn chunk_mask_handles_negative_and_empty_coords() {
        let empty = build_chunk_mask(std::iter::empty());
        assert_eq!(empty.bounds, [0, 0, 0, 0]);
        assert_eq!(empty.solid_words, vec![0]);
        assert_eq!(empty.translucent_words, vec![0]);

        // Isolated sparse columns have no interior cells after 1-chunk erosion,
        // but remain resident for translucent-water cutout.
        let sparse = [(-5, -3), (-5, 0), (0, 0), (3, -2), (3, 1)];
        let sparse_mask = build_chunk_mask(sparse.iter().copied());
        assert_eq!(sparse_mask.bounds, [-5, -3, 9, 5]);
        assert_eq!(sparse_mask.solid_words, vec![0, 0]);
        let set_bits: u32 = sparse_mask.translucent_words.iter().map(|w| w.count_ones()).sum();
        assert_eq!(set_bits, sparse.len() as u32);
    }

    #[test]
    fn chunk_mask_cuts_water_on_outer_ring_but_only_interior_opaque() {
        let mut present = Vec::new();
        for cz in -2..=2 {
            for cx in -2..=2 {
                present.push((cx, cz));
            }
        }
        let mask = build_chunk_mask(present.iter().copied());
        assert_eq!(mask.bounds, [-2, -2, 5, 5]);
        let is_set = |words: &[u32], cx: i32, cz: i32| -> bool {
            let bounds = mask.bounds;
            let lx = cx - bounds[0];
            let lz = cz - bounds[1];
            if lx < 0 || lz < 0 || lx >= bounds[2] || lz >= bounds[3] {
                return false;
            }
            let bit = (lz * bounds[2] + lx) as usize;
            (words[bit >> 5] & (1u32 << (bit & 31))) != 0
        };
        for cz in -2..=2 {
            for cx in -2..=2 {
                let interior = (-1..=1).contains(&cx) && (-1..=1).contains(&cz);
                assert_eq!(
                    is_set(&mask.solid_words, cx, cz),
                    interior,
                    "unexpected opaque mask bit for ({cx},{cz}) in 5x5 block"
                );
                assert!(
                    is_set(&mask.translucent_words, cx, cz),
                    "outer-ring column ({cx},{cz}) must cut out translucent LOD water"
                );
            }
        }

        // Cross/plus shape: only center has all 4 cardinal neighbors.
        let plus = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)];
        let plus_mask = build_chunk_mask(plus.iter().copied());
        assert_eq!(plus_mask.bounds, [-1, -1, 3, 3]);
        assert_eq!(plus_mask.solid_words, vec![1u32 << 4]);
        let set_bits: u32 = plus_mask.translucent_words.iter().map(|w| w.count_ones()).sum();
        assert_eq!(set_bits, plus.len() as u32);
    }

    /// RD=2 regression: columns that were real and meshed, then left the render
    /// distance while the streamer still holds them, are not drawn by the near
    /// pass. They must not cut out translucent LOD water/ice (or opaque LOD), or
    /// the held ring behind the player loses its water and ice until unloaded.
    #[test]
    fn drawn_near_columns_exclude_held_ring_but_keep_visible_layers() {
        let from = (0, 0);
        let radius = 2;
        // The near view at RD=2 is the 5x5 block [-2..=2]^2 (one column of slack
        // per axis, `in_view_distance`). Interior columns carry opaque and
        // translucent quads; the outer ring is opaque only.
        let mut visible = Vec::new();
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(
                    crate::streaming::in_view_distance(from, radius, cx, cz),
                    "({cx},{cz}) must be in the RD=2 view"
                );
                visible.push(NearDrawnSection {
                    column: (cx, cz),
                    opaque: true,
                    translucent: cx.abs() < 2 && cz.abs() < 2,
                });
            }
        }
        // Held columns: they were in view and stay resident/meshed out to
        // radius+3 (`Ranges::chunk_kept`), but the near pass no longer draws
        // them, so the walk does not list them. (3,-2)..(3,2) are inside the
        // mask bounds below, so their absent bits are actually checked.
        let held = [(3, -2), (3, -1), (3, 0), (3, 1), (3, 2), (0, 3), (-3, 0)];
        for &(cx, cz) in &held {
            assert!(
                !crate::streaming::in_view_distance(from, radius, cx, cz),
                "({cx},{cz}) must be outside the near view"
            );
        }
        // A column leaving over far terrain (`beyond`: lod_cutout / lod_leaving)
        // IS drawn faded by the near pass, so its translucent LOD must be cut.
        let beyond = (4, 0);
        visible.push(NearDrawnSection {
            column: beyond,
            opaque: true,
            translucent: true,
        });
        // Empty sections (both flags false) select no column.
        visible.push(NearDrawnSection {
            column: (-4, -4),
            opaque: false,
            translucent: false,
        });

        // CPU frame: `visible` is the whole near draw list.
        let cpu = drawn_near_columns(visible.iter().copied(), std::iter::empty());
        assert_eq!(cpu.translucent.len(), 3 * 3 + 1, "interior 3x3 + beyond");
        assert!(cpu.translucent.contains(&beyond));
        for &col in &held {
            assert!(
                !cpu.translucent.contains(&col),
                "held {col:?} cuts translucent LOD"
            );
            assert!(!cpu.opaque.contains(&col), "held {col:?} cuts opaque LOD");
        }
        assert!(!cpu.opaque.contains(&(-4, -4)));
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(cpu.opaque.contains(&(cx, cz)));
            }
        }

        // GPU-culled frame: pure-solid near sections are drawn from GPU records
        // and omitted from `visible`; the walk lists only sections with
        // translucent quads or without a GPU record. The in-view complete near
        // columns are supplied separately so opaque LOD stays cut under them.
        let mut gpu_visible: Vec<NearDrawnSection> =
            visible.iter().copied().filter(|s| s.translucent).collect();
        gpu_visible.push(NearDrawnSection {
            column: (2, 0),
            opaque: true,
            translucent: false,
        });
        let gpu_opaque: Vec<(i32, i32)> = (-2..=2)
            .flat_map(|cz| (-2..=2).map(move |cx| (cx, cz)))
            .collect();
        let gpu = drawn_near_columns(gpu_visible, gpu_opaque);
        assert_eq!(gpu.translucent, cpu.translucent);
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(
                    gpu.opaque.contains(&(cx, cz)),
                    "({cx},{cz}) opaque near must cut LOD"
                );
            }
        }
        for &col in &held {
            assert!(
                !gpu.opaque.contains(&col),
                "held {col:?} cuts opaque LOD on GPU frames"
            );
            assert!(!gpu.translucent.contains(&col));
        }
        assert!(
            gpu.opaque.contains(&beyond),
            "past-distance fading section is still drawn"
        );

        // Masks: translucent bits are raw drawn coverage; opaque bits are the
        // eroded interior of the drawn opaque set.
        for cols in [&cpu, &gpu] {
            let mask = build_chunk_mask_for_drawn(cols);
            let is_set = |words: &[u32], cx: i32, cz: i32| -> bool {
                let [min_cx, min_cz, w, h] = mask.bounds;
                let lx = cx - min_cx;
                let lz = cz - min_cz;
                if lx < 0 || lz < 0 || lx >= w || lz >= h {
                    return false;
                }
                let bit = (lz * w + lx) as usize;
                (words[bit >> 5] & (1u32 << (bit & 31))) != 0
            };
            for cz in -2..=2 {
                for cx in -2..=2 {
                    assert_eq!(
                        is_set(&mask.translucent_words, cx, cz),
                        cx.abs() < 2 && cz.abs() < 2,
                        "translucent bits for ({cx},{cz}) must be exactly the drawn translucent columns"
                    );
                    assert_eq!(
                        is_set(&mask.solid_words, cx, cz),
                        cx.abs() < 2 && cz.abs() < 2,
                        "solid bits for ({cx},{cz}) must be the eroded interior of the drawn opaque columns"
                    );
                }
            }
            // The fading column at (4,0) is drawn translucent, so its LOD
            // translucent is cut; it has no opaque neighbours inside the drawn
            // set, so erosion leaves opaque LOD filling behind it.
            assert!(is_set(&mask.translucent_words, beyond.0, beyond.1));
            assert!(!is_set(&mask.solid_words, beyond.0, beyond.1));
            for &(cx, cz) in &held {
                assert!(
                    !is_set(&mask.translucent_words, cx, cz),
                    "held column ({cx},{cz}) must not suppress LOD water/ice"
                );
                assert!(
                    !is_set(&mask.solid_words, cx, cz),
                    "held column ({cx},{cz}) must not suppress opaque LOD"
                );
            }
        }

        // No drawn columns: both masks stay empty and cut nothing.
        let none = build_chunk_mask_for_drawn(&DrawnNearColumns::default());
        assert_eq!(none.bounds, [0, 0, 0, 0]);
        assert_eq!(none.solid_words, vec![0]);
        assert_eq!(none.translucent_words, vec![0]);
    }

    /// GPU-only opaque columns (no translucent near geometry at all) still
    /// produce an eroded opaque mask and an empty translucent mask.
    #[test]
    fn drawn_mask_handles_gpu_only_opaque_columns() {
        let gpu_opaque: Vec<(i32, i32)> = (-2..=2)
            .flat_map(|cz| (-2..=2).map(move |cx| (cx, cz)))
            .collect();
        let cols = drawn_near_columns(std::iter::empty(), gpu_opaque);
        assert!(cols.translucent.is_empty());
        let mask = build_chunk_mask_for_drawn(&cols);
        assert_eq!(mask.bounds, [-2, -2, 5, 5]);
        assert!(mask.translucent_words.iter().all(|&w| w == 0));
        // The interior 3x3 of the 5x5 block has all four cardinal neighbours.
        let set_bits: u32 = mask.solid_words.iter().map(|w| w.count_ones()).sum();
        assert_eq!(set_bits, 9);
        let expected: u32 = [6, 7, 8, 11, 12, 13, 16, 17, 18]
            .iter()
            .map(|&b| 1u32 << b)
            .sum();
        assert_eq!(mask.solid_words, vec![expected]);
    }

    #[test]
    fn camera_moved_for_hiz_guards_panning_and_allows_steady() {
        let proj = Mat4::perspective_rh(70.0_f32.to_radians(), 16.0 / 9.0, 65536.0, 0.05);
        let v1 = proj * Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let v2 =
            proj * Mat4::look_to_rh(Vec3::ZERO, Vec3::new(0.02, 0.0, -1.0).normalize(), Vec3::Y);
        assert!(camera_moved_for_hiz(None, v1));
        assert!(!camera_moved_for_hiz(Some(v1), v1));
        assert!(camera_moved_for_hiz(Some(v1), v2));
    }

    #[test]
    fn flythrough_360_turn_at_y1000_and_spyglass_zoom_subdivision() {
        // Mirror exact s_screen + 6-plane frustum math from voxel_lod_traverse.wgsl.
        let project_s_screen = |vp: Mat4, bmin: Vec3, bmax: Vec3| -> (bool, f32) {
            let planes = extract_frustum_planes(vp.to_cols_array_2d());
            let size = (bmax.x - bmin.x).max(32.0);
            let margin = (size * 0.05).max(2.0);
            for p in planes {
                let pv = Vec3::new(
                    if p[0] >= 0.0 { bmax.x } else { bmin.x },
                    if p[1] >= 0.0 { bmax.y } else { bmin.y },
                    if p[2] >= 0.0 { bmax.z } else { bmin.z },
                );
                if p[0] * pv.x + p[1] * pv.y + p[2] * pv.z + p[3] < -margin {
                    return (false, 0.0);
                }
            }
            let mut pts = [Vec3::ZERO; 8];
            for (i, pt) in pts.iter_mut().enumerate() {
                let c = Vec3::new(
                    if (i & 1) != 0 { bmax.x } else { bmin.x },
                    if (i & 2) != 0 { bmax.y } else { bmin.y },
                    if (i & 4) != 0 { bmax.z } else { bmin.z },
                );
                let clip = vp * c.extend(1.0);
                if clip.w <= 0.0 {
                    return (true, 1.0);
                }
                let ndc = clip.truncate() / clip.w;
                *pt = Vec3::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
            }
            let cross2 = |a: Vec3, b: Vec3| (a.x * b.y - a.y * b.x).abs();
            let s = 0.5
                * (cross2(pts[1] - pts[0], pts[2] - pts[0])
                    + cross2(pts[1] - pts[0], pts[4] - pts[0])
                    + cross2(pts[4] - pts[0], pts[2] - pts[0])
                    + cross2(pts[6] - pts[7], pts[5] - pts[7])
                    + cross2(pts[6] - pts[7], pts[3] - pts[7])
                    + cross2(pts[3] - pts[7], pts[5] - pts[7]));
            (true, s)
        };

        let (w, h) = (2560.0f32, 1369.0f32);
        let min_sss = (96.0_f32.powi(2)) / (w * h);

        // 1. Spyglass zoom (70 deg -> 7 deg FOV) on a distant L1 brick (64x64 at 2000 blocks):
        // must NOT trigger L0 at normal 70 deg FOV (avoiding 300k+ distant L0 bricks),
        // but MUST increase s_screen dramatically and cross min_sss under spyglass zoom.
        let bmin = Vec3::new(-32.0, -32.0, -2032.0);
        let bmax = Vec3::new(32.0, 32.0, -1968.0);
        let normal_vp = Mat4::perspective_rh(70.0_f32.to_radians(), w / h, 65536.0, 0.05)
            * Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let spyglass_vp = Mat4::perspective_rh(7.0_f32.to_radians(), w / h, 65536.0, 0.05)
            * Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let (vis_n, s_normal) = project_s_screen(normal_vp, bmin, bmax);
        let (vis_s, s_spyglass) = project_s_screen(spyglass_vp, bmin, bmax);
        assert!(vis_n && vis_s);
        assert!(
            s_normal < min_sss,
            "normal FOV at 2000 blocks must NOT subdivide L1->L0: s_normal={s_normal}, min_sss={min_sss}"
        );
        assert!(
            s_spyglass > s_normal * 50.0,
            "spyglass must boost s_screen by >50x: normal={s_normal}, spyglass={s_spyglass}"
        );
        assert!(
            s_spyglass > min_sss,
            "spyglass s_screen ({s_spyglass}) must exceed min_sss ({min_sss}) to refine L1->L0"
        );

        // 2. Full 360-degree turn at Y=1000 looking slightly downward (-25 deg pitch):
        // every 45-deg heading must see ground L4 bricks and trigger Hi-Z reset on turn.
        let proj = Mat4::perspective_rh(70.0_f32.to_radians(), w / h, 65536.0, 0.05);
        let pitch = (-25.0_f32).to_radians();
        let mut prev_vp = None;
        for step in 0..8 {
            let yaw = (step as f32 * 45.0).to_radians();
            let dir = Vec3::new(
                yaw.sin() * pitch.cos(),
                pitch.sin(),
                -yaw.cos() * pitch.cos(),
            )
            .normalize();
            let vp = proj * Mat4::look_to_rh(Vec3::ZERO, dir, Vec3::Y);
            assert!(
                camera_moved_for_hiz(prev_vp, vp),
                "45-deg turn step {step} must invalidate stale Hi-Z"
            );
            prev_vp = Some(vp);

            // Ground L4 brick at 2000 blocks ahead along yaw, Y=0..512 (cam at Y=1000 -> -1000..-488).
            let gx = yaw.sin() * 2000.0;
            let gz = -yaw.cos() * 2000.0;
            let (vis, _) = project_s_screen(
                vp,
                Vec3::new(gx - 256.0, -1000.0, gz - 256.0),
                Vec3::new(gx + 256.0, -488.0, gz + 256.0),
            );
            assert!(
                vis,
                "ground L4 brick must remain visible at Y=1000 on heading {} deg",
                step * 45
            );
        }

        // 3. Fly-through chunk_mask pacing check (64 steps across moving 32-chunk RD):
        // must complete well under micro-stutter budget (< 100 ms total for 64 frames).
        let t0 = std::time::Instant::now();
        for step in 0..64 {
            let cols = (-16..=16)
                .flat_map(move |dz| (-16..=16).map(move |dx| (step + dx, dz)));
            let mask = build_chunk_mask(cols);
            assert_eq!(mask.bounds[2], 33);
            assert!(!mask.solid_words.is_empty());
            assert!(!mask.translucent_words.is_empty());
        }
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(100),
            "64-frame fly-through chunk_mask build exceeded pacing budget: {:?}",
            t0.elapsed()
        );
    }
