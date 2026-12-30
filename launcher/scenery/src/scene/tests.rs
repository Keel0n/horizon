use super::*;

/// The website's own code (horizon-scene.tsx's `rng`, `buildScene`, `renderPixels`, run in
/// Node at 1280 × 772) gave these: the first draws of seed 7, the scene's measures, each cloud's
/// row, size and mask sum, and an FNV-1a hash of its whole pixel buffer at 0 s and 5.3 s.
#[test]
fn the_scene_matches_the_website_pixel_for_pixel() {
    let mut r = Rng(7);
    let draws: Vec<f64> = (0..3).map(|_| r.next()).collect();
    assert_eq!(
        draws,
        [0.011704753153026104, 0.06195825757458806, 0.97690763277933]
    );
    let m = Model::new(1280., 772.);
    assert_eq!(
        (m.px, m.w, m.h, m.horizon, m.sun),
        (4., 320, 193, 161, (230, 147, 25))
    );
    assert_eq!(m.stars.len(), 159);
    assert_eq!(
        (m.stars[0].x, m.stars[0].y),
        (14.982084035873413, 5.233893274599216)
    );
    let clouds: Vec<_> = m
        .clouds
        .iter()
        .map(|c| (c.y, c.w, c.h, c.mask.iter().map(|&v| v as u32).sum::<u32>()))
        .collect();
    assert_eq!(
        clouds,
        [
            (134, 60, 15, 437),
            (126, 39, 9, 250),
            (124, 32, 7, 202),
            (133, 42, 3, 245),
            (144, 48, 6, 353),
            (138, 54, 4, 270),
            (151, 61, 4, 308),
            (139, 36, 6, 225)
        ]
    );
    assert_eq!(fnv(&composite(&m, 0.)), 0xa8f0b1c50b378d7a);
    assert_eq!(fnv(&composite(&m, 5.3)), 0x6c05b4e8bdbbd1fc);
}

/// The pixel layer as the website's buffer holds it (`-1` empty), built from what this module
/// draws: the runs, the ridges' images, and the fireflies mixed in as `renderPixels` does.
fn composite(m: &Model, time: f64) -> Vec<i64> {
    let (w, h) = (m.w as usize, m.h as usize);
    let mut buf = vec![-1i64; w * h];
    for (x, y, len, c) in m.runs(time, (0., 0.)) {
        for dx in 0..len {
            buf[y as usize * w + (x + dx) as usize] = c as i64;
        }
    }
    for n in 0..m.ridges.len() {
        let (texels, cols, rows, top) = m.ridge_texels(n, 0);
        for row in 0..rows {
            for col in MARGIN..MARGIN + m.w {
                let [r, g, b, a] = texels[(row * cols + col) as usize];
                let y = top + row;
                if a > 0 && y >= 0 && y < m.h {
                    buf[y as usize * w + (col - MARGIN) as usize] =
                        ((r as i64) << 16) | ((g as i64) << 8) | b as i64;
                }
            }
        }
    }
    for f in &m.flies {
        let a = (time * f.blink + f.phase).sin().max(0.).powi(3);
        if a < 0.05 {
            continue;
        }
        let x = round(f.x + (time * 0.35 + f.phase).sin() * 5.) as i32;
        let y = round(f.y + (time * 0.5 + f.phase * 1.7).sin() * 2.5) as i32;
        if x < 1 || x >= m.w - 1 || y < 1 || y >= m.h - 1 {
            continue;
        }
        let i = y as usize * w + x as usize;
        if buf[i] < 0 {
            continue;
        }
        buf[i] = mix(buf[i] as u32, FIREFLY, a) as i64;
        for j in [i - 1, i + 1, i - w, i + w] {
            if buf[j] >= 0 {
                buf[j] = mix(buf[j] as u32, FIREFLY, a * 0.25) as i64;
            }
        }
    }
    buf
}

fn fnv(values: &[i64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &v in values {
        let mut x = (v + 1) as u32;
        for _ in 0..4 {
            h ^= (x & 0xff) as u64;
            h = h.wrapping_mul(0x100000001b3);
            x >>= 8;
        }
    }
    h
}

#[test]
fn the_accent_tint_keeps_luminance_and_takes_the_hue_like_css() {
    // Compositing and Blending's SetLum: grey at 0.5 under pure red is (1, 2/7, 2/7).
    let c = color_blend([0.5; 3], [1., 0., 0.]);
    assert!((c[0] - 1.).abs() < 1e-9 && (c[1] - 2. / 7.).abs() < 1e-9 && c[1] == c[2]);
    // Luminance is kept, darks stay dark and a grey tint makes the scene grey.
    let lum = |c: [f64; 3]| 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
    let night = rgb(SKY[1]);
    let teal = rgb(horizon_theme::glass::mix_oklab(0x0f766e, 0x767676, 0.58));
    assert!((lum(color_blend(night, teal)) - lum(night)).abs() < 1e-9);
    let grey = color_blend(rgb(SUN[0]), [0.4; 3]);
    assert!(grey[0] == grey[1] && grey[1] == grey[2]);
    // No tint for the violet: the scene is the website's.
    assert_eq!(tinted_u32(HALO, None), HALO);
}

#[test]
fn mix_cuts_channels_like_javascript() {
    assert_eq!(mix(0x000000, 0xffffff, 0.5), 0x7f7f7f);
    assert_eq!(mix(0x102030, 0x102030, 0.3), 0x102030);
}

#[test]
fn the_land_sits_at_the_bottom_with_the_sun_right_of_centre() {
    let m = Model::new(1280., 772.);
    assert_eq!(m.px, 4.);
    assert!(m.sun.0 > m.w / 2);
    assert!(m.horizon > m.h / 2 && m.horizon < m.h);
    // Every column of the nearest ridge reaches the bottom.
    let (texels, cols, rows, _) = m.ridge_texels(2, 0);
    assert!((0..cols).all(|c| texels[((rows - 1) * cols + c) as usize][3] == 255));
}

/// Why the backdrop can be tinted after its blur: with no gamut clipping, `color` blend is
/// linear in the backdrop, so blur (an average) and tint commute.
#[test]
fn tinting_commutes_with_blurring_when_nothing_clips() {
    let (a, b, t) = ([0.4, 0.3, 0.5], [0.5, 0.4, 0.3], [0.2, 0.5, 0.3]);
    let mean = [0, 1, 2].map(|i| (a[i] + b[i]) / 2.);
    let tint_then_blur = {
        let (x, y) = (color_blend(a, t), color_blend(b, t));
        [0, 1, 2].map(|i| (x[i] + y[i]) / 2.)
    };
    let blur_then_tint = color_blend(mean, t);
    for i in 0..3 {
        assert!((tint_then_blur[i] - blur_then_tint[i]).abs() < 1e-9);
    }
}

/// #12062: with the blur at 0 px, a plate shows the scene's texels as squares, not filtered
/// into each other; with a blur, it still reads between texel centres.
#[test]
fn no_blur_reads_texels_as_squares() {
    let backdrop = |sharp| Backdrop {
        w: 2,
        h: 1,
        px: 4.,
        glass: vec![[0.; 3], [1.; 3]],
        float: vec![[0.; 3], [1.; 3]],
        tint: None,
        sharp,
    };
    let (black, white) = ([0f32; 3], [1f32; 3]);
    // Just left of the edge between the two texels.
    assert_eq!(backdrop(true).at(false, 3.9, 2.), black);
    assert_eq!(backdrop(true).at(false, 4.1, 2.), white);
    let soft = backdrop(false).at(false, 3.9, 2.);
    assert!(soft[0] > 0.3 && soft[0] < 0.7, "{soft:?}");
    // Model::new with blur 0 makes a sharp backdrop.
    assert!(Backdrop::new(&Model::new(320., 200.), 0., false).sharp);
    assert!(!Backdrop::new(&Model::new(320., 200.), 24., false).sharp);
}
