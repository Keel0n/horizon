//! Real timed generation benchmark for direct hierarchical `L4`/`L3`/`L2`
//! surface pregeneration vs raw surface-only `L0` chunk generation on the local CPU.
//!
//! Uses Horizon's real `OverworldGenerator::worker().lod_grid(..., approximate = true)`
//! and `Brick32::encode()` (`HVB2` Deflate) with zero mock terrain.
//!
//! Usage:
//!   cargo run --locked --profile fast -p horizon-client --example voxel_lod_pregen_bench -- <resources_dir> [--seed 42] [--threads 4]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use horizon_voxel_lod::{BRICK_SIZE, Brick32, BrickKey, OpacityClass, PackedVoxel, ShapeHint};
use horizon_world::worldgen::generator::{GeneratorData, OverworldGenerator};

type Error = Box<dyn std::error::Error + Send + Sync>;

fn disk_brick_count(radius_chunks: u32, chunks_per_brick_side: u32) -> usize {
    let r = radius_chunks.div_ceil(chunks_per_brick_side) as i32;
    let r2 = i64::from(r) * i64::from(r);
    let mut count = 0usize;
    for dz in -r..=r {
        for dx in -r..=r {
            if i64::from(dx) * i64::from(dx) + i64::from(dz) * i64::from(dz) <= r2 {
                count += 1;
            }
        }
    }
    count
}

fn disk_coords(radius_chunks: u32, chunks_per_brick_side: u32) -> Vec<(i32, i32)> {
    let r = radius_chunks.div_ceil(chunks_per_brick_side) as i32;
    let r2 = i64::from(r) * i64::from(r);
    let mut coords = Vec::new();
    for dz in -r..=r {
        for dx in -r..=r {
            let d2 = i64::from(dx) * i64::from(dx) + i64::from(dz) * i64::from(dz);
            if d2 <= r2 {
                coords.push((d2, dx, dz));
            }
        }
    }
    coords.sort_unstable_by_key(|&(d2, x, z)| (d2, x, z));
    coords.into_iter().map(|(_, x, z)| (x, z)).collect()
}

fn build_and_encode_brick(
    worker: &mut horizon_world::worldgen::generator::GeneratorWorker,
    level: u8,
    bx: i32,
    bz: i32,
    sea_level: i32,
) -> usize {
    let scale = 1i32 << level;
    let brick_blocks = (BRICK_SIZE as i32) * scale;
    let min_x = bx * brick_blocks;
    let min_z = bz * brick_blocks;
    let cols = match worker.lod_grid(
        min_x + scale / 2,
        min_z + scale / 2,
        scale,
        BRICK_SIZE,
        true,
    ) {
        Ok(c) => c,
        Err(_) => return 0,
    };

    let sea_vy = (sea_level - 1).div_euclid(scale);
    let mut ground_vy = [0i32; BRICK_SIZE * BRICK_SIZE];
    let mut water_vy = [i32::MIN; BRICK_SIZE * BRICK_SIZE];
    let mut present = [false; BRICK_SIZE * BRICK_SIZE];
    let mut voxels = [PackedVoxel::AIR; BRICK_SIZE * BRICK_SIZE];
    let mut water_vox = [PackedVoxel::AIR; BRICK_SIZE * BRICK_SIZE];

    let stone = PackedVoxel::new(1, 1, 15, 0, OpacityClass::Opaque, ShapeHint::FullCube);
    for (i, (surf_opt, _)) in cols.iter().take(BRICK_SIZE * BRICK_SIZE).enumerate() {
        let Some(surf) = surf_opt else {
            continue;
        };
        present[i] = true;
        let biome = surf.biome.0.min(511) as u16;
        let mat_id = (surf.state.0 % 512).max(1);
        voxels[i] = PackedVoxel::new(
            mat_id,
            biome,
            15,
            0,
            OpacityClass::Opaque,
            ShapeHint::FullCube,
        );
        let g = (surf.height - 1).div_euclid(scale);
        if let Some((wt, wstate)) = surf.water
            && wt > surf.height
        {
            let w = (wt - 1).div_euclid(scale);
            water_vy[i] = w;
            ground_vy[i] = g.min(w - 1);
            water_vox[i] = PackedVoxel::new(
                (wstate.0 % 512).max(1),
                biome,
                15,
                0,
                OpacityClass::Translucent,
                ShapeHint::FullCube,
            );
        } else {
            ground_vy[i] = g;
        }
    }

    let mut brick = Brick32::empty();
    let mut total_bytes = 0usize;
    let brick_h = (BRICK_SIZE as i32) * scale;
    let mut upper_brick: Option<Brick32> = None;

    for lz in 0..BRICK_SIZE {
        for lx in 0..BRICK_SIZE {
            let idx = lz * BRICK_SIZE + lx;
            if !present[idx] {
                continue;
            }
            let top_g = ground_vy[idx];
            let mut min_nbr_g = top_g;
            if lx > 0 && present[idx - 1] {
                min_nbr_g = min_nbr_g.min(ground_vy[idx - 1]);
            }
            if lx + 1 < BRICK_SIZE && present[idx + 1] {
                min_nbr_g = min_nbr_g.min(ground_vy[idx + 1]);
            }
            if lz > 0 && present[idx - BRICK_SIZE] {
                min_nbr_g = min_nbr_g.min(ground_vy[idx - BRICK_SIZE]);
            }
            if lz + 1 < BRICK_SIZE && present[idx + BRICK_SIZE] {
                min_nbr_g = min_nbr_g.min(ground_vy[idx + BRICK_SIZE]);
            }
            let is_edge = lx == 0 || lx + 1 == BRICK_SIZE || lz == 0 || lz + 1 == BRICK_SIZE;
            if is_edge && top_g > sea_vy {
                min_nbr_g = min_nbr_g.min(sea_vy);
            }
            let floor_g = min_nbr_g.max(sea_vy - 4).max(0);
            for vy in floor_g.min(top_g)..=top_g {
                let v = if vy == top_g { voxels[idx] } else { stone };
                let world_y = vy * scale;
                if world_y >= brick_h {
                    let ly = vy.rem_euclid(BRICK_SIZE as i32) as usize;
                    upper_brick
                        .get_or_insert_with(Brick32::empty)
                        .set(lx, ly, lz, v);
                } else {
                    brick.set(lx, vy.max(0) as usize, lz, v);
                }
            }
            let w_vy = water_vy[idx];
            if w_vy > top_g {
                for vy in (top_g + 1)..=w_vy {
                    let world_y = vy * scale;
                    if world_y >= brick_h {
                        let ly = vy.rem_euclid(BRICK_SIZE as i32) as usize;
                        upper_brick.get_or_insert_with(Brick32::empty).set(
                            lx,
                            ly,
                            lz,
                            water_vox[idx],
                        );
                    } else {
                        brick.set(lx, vy.max(0) as usize, lz, water_vox[idx]);
                    }
                }
            }
        }
    }

    if !brick.is_empty() {
        brick.compact();
        total_bytes += brick.encode().len();
    }
    if let Some(mut ub) = upper_brick
        && !ub.is_empty()
    {
        ub.compact();
        total_bytes += ub.encode().len();
    }
    let _ = BrickKey::new(level, bx, 0, bz);
    total_bytes
}

fn bench_bricks(
    generator: &OverworldGenerator,
    level: u8,
    coords: &[(i32, i32)],
    sea_level: i32,
    threads: usize,
) -> (f64, u64) {
    let coords = Arc::new(coords.to_vec());
    let next_idx = Arc::new(AtomicUsize::new(0));
    let total_bytes = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let sib = generator.sibling();
        let coords = Arc::clone(&coords);
        let next_idx = Arc::clone(&next_idx);
        let total_bytes = Arc::clone(&total_bytes);
        handles.push(thread::spawn(move || {
            let mut worker = sib.worker();
            let mut local_bytes = 0u64;
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                let Some(&(bx, bz)) = coords.get(idx) else {
                    break;
                };
                local_bytes += build_and_encode_brick(&mut worker, level, bx, bz, sea_level) as u64;
            }
            total_bytes.fetch_add(local_bytes, Ordering::Relaxed);
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    let secs = start.elapsed().as_secs_f64();
    (secs, total_bytes.load(Ordering::Relaxed))
}

fn bench_l0_chunks(
    generator: &OverworldGenerator,
    chunk_count: usize,
    threads: usize,
) -> (f64, u64) {
    let next_idx = Arc::new(AtomicUsize::new(0));
    let total_bytes = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let mut handles = Vec::new();
    let side_chunks = (chunk_count as f64).sqrt().ceil() as i32;
    for _ in 0..threads.max(1) {
        let sib = generator.sibling();
        let next_idx = Arc::clone(&next_idx);
        let total_bytes = Arc::clone(&total_bytes);
        handles.push(thread::spawn(move || {
            let mut worker = sib.worker();
            let mut local_bytes = 0u64;
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= chunk_count {
                    break;
                }
                let cx = (idx as i32 % side_chunks) - side_chunks / 2;
                let cz = (idx as i32 / side_chunks) - side_chunks / 2;
                let Ok(cols) = worker.lod_grid(cx * 16, cz * 16, 1, 16, false) else {
                    continue;
                };
                let mut brick = Brick32::empty();
                for (i, (surf_opt, _)) in cols.iter().take(256).enumerate() {
                    if let Some(surf) = surf_opt {
                        let mat_id = (surf.state.0 % 512).max(1);
                        let biome = surf.biome.0.min(511) as u16;
                        let vy = surf.height.rem_euclid(32) as usize;
                        brick.set(
                            i & 15,
                            vy,
                            (i >> 4) & 15,
                            PackedVoxel::new(
                                mat_id,
                                biome,
                                15,
                                0,
                                OpacityClass::Opaque,
                                ShapeHint::FullCube,
                            ),
                        );
                    }
                }
                brick.compact();
                local_bytes += brick.encode().len() as u64;
            }
            total_bytes.fetch_add(local_bytes, Ordering::Relaxed);
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    let secs = start.elapsed().as_secs_f64();
    (secs, total_bytes.load(Ordering::Relaxed))
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let resources = PathBuf::from(
        args.next()
            .ok_or("usage: voxel_lod_pregen_bench <resources_dir> [--seed 42] [--threads 4]")?,
    );
    let mut seed = 42i64;
    let mut threads = 4usize;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => seed = args.next().ok_or("--seed N")?.parse()?,
            "--threads" => threads = args.next().ok_or("--threads N")?.parse()?,
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }

    let registry = Box::leak(Box::new(horizon_world::level::data::load_registry(
        &resources,
    )?));
    let t0 = Instant::now();
    let data = GeneratorData::load(&resources.join("worldgen"), registry)?;
    let generator =
        OverworldGenerator::for_dimension(data, seed, "minecraft:normal", "minecraft:overworld")?;
    let sea_level = generator.sea_level();
    println!(
        "=== Horizon 3D Voxel LOD Direct Pregen Benchmark (seed={seed}, threads={threads}, sea_level={sea_level}, ready in {:.2}s) ===",
        t0.elapsed().as_secs_f64()
    );

    // Warm up caches across threads.
    let mut warm = generator.worker();
    warm.lod_grid(0, 0, 16, 32, true)?;

    // 1. Direct L4 (512x512 blocks/brick = 1024 chunks/brick) — real wall-clock timings.
    println!(
        "\n--- Direct L4 (1 voxel = 16x16 blocks, 1 brick = 512x512 blocks = 1024 chunks) ---"
    );
    let mut l4_ms_per_brick_sample = 0.0f64;
    let mut l4_bytes_per_brick_sample = 0.0f64;
    for r in [64u32, 256, 512, 1024] {
        let coords = disk_coords(r, 32);
        let (secs, bytes) = bench_bricks(&generator, 4, &coords, sea_level, threads);
        let n = coords.len();
        let bps = n as f64 / secs;
        let equiv_chunks = n as u64 * 1024;
        let cps = equiv_chunks as f64 / secs;
        let mib = bytes as f64 / (1024.0 * 1024.0);
        println!(
            "L4 radius={r:>5} chunks | bricks={n:>5} | equiv_chunks={equiv_chunks:>9} | time={secs:>7.3}s | {bps:>7.1} bricks/s | {cps:>10.0} chunks/s | HVB2={mib:>6.2} MiB ({:.0} B/brick)",
            bytes as f64 / n.max(1) as f64
        );
        if r == 512 {
            l4_ms_per_brick_sample = (secs * 1000.0) / n as f64;
            l4_bytes_per_brick_sample = bytes as f64 / n as f64;
        }
    }

    // Extrapolate radius=10000 from a real 1024-brick timed sample (4 threads).
    let n_10000 = disk_brick_count(10_000, 32);
    let sample_10000 = disk_coords(10_000, 32)
        .into_iter()
        .take(512)
        .collect::<Vec<_>>();
    let (sample_secs, sample_bytes) =
        bench_bricks(&generator, 4, &sample_10000, sea_level, threads);
    let bps_sample = sample_10000.len() as f64 / sample_secs;
    let est_secs_10000 = n_10000 as f64 / bps_sample;
    let est_mib_10000 =
        (n_10000 as f64 * (sample_bytes as f64 / sample_10000.len() as f64)) / (1024.0 * 1024.0);
    let equiv_10000 = n_10000 as u64 * 1024;
    println!(
        "L4 radius=10000 chunks | bricks={n_10000:>5} | equiv_chunks={equiv_10000:>9} | est_time={est_secs_10000:>7.1}s ({:.2} min) | {bps_sample:>7.1} bricks/s | {:>10.0} chunks/s | est_HVB2={est_mib_10000:>6.1} MiB [extrapolated from {}-brick timed sample: {:.3}s, {:.2} ms/brick eff, prior r=512 {:.2} ms/brick / {:.0} B/brick]",
        est_secs_10000 / 60.0,
        equiv_10000 as f64 / est_secs_10000,
        sample_10000.len(),
        sample_secs,
        (sample_secs * 1000.0) / sample_10000.len() as f64,
        l4_ms_per_brick_sample,
        l4_bytes_per_brick_sample,
    );

    // 2. Hierarchical rings: L4 outer + L3 (<= 256 chunks) + L2 (<= 64 chunks).
    println!("\n--- Hierarchical (L4 full + L3 <=256ch + L2 <=64ch) ---");
    for r in [256u32, 512, 1024] {
        let l4_coords = disk_coords(r, 32);
        let l3_coords = disk_coords(r.min(256), 16);
        let l2_coords = disk_coords(r.min(64), 8);
        let t = Instant::now();
        let (_, b4) = bench_bricks(&generator, 4, &l4_coords, sea_level, threads);
        let (_, b3) = bench_bricks(&generator, 3, &l3_coords, sea_level, threads);
        let (_, b2) = bench_bricks(&generator, 2, &l2_coords, sea_level, threads);
        let secs = t.elapsed().as_secs_f64();
        let total_bricks = l4_coords.len() + l3_coords.len() + l2_coords.len();
        let bytes = b4 + b3 + b2;
        let mib = bytes as f64 / (1024.0 * 1024.0);
        let equiv_chunks = l4_coords.len() as u64 * 1024;
        println!(
            "Hier radius={r:>4} chunks | L4={} L3={} L2={} (tot={total_bricks}) | time={secs:>7.3}s | {:>7.1} bricks/s | {:>10.0} equiv_ch/s | HVB2={mib:>6.2} MiB",
            l4_coords.len(),
            l3_coords.len(),
            l2_coords.len(),
            total_bricks as f64 / secs,
            equiv_chunks as f64 / secs,
        );
    }

    // 3. Raw surface-only L0 sample (16x16 full-res columns per chunk).
    println!("\n--- Raw Surface-Only L0 (1 voxel = 1x1 block, approximate=false) ---");
    let l0_sample = 64usize;
    let (l0_secs, l0_bytes) = bench_l0_chunks(&generator, l0_sample, threads);
    let l0_cps = l0_sample as f64 / l0_secs;
    println!(
        "L0 sample={l0_sample} chunks | time={l0_secs:>7.3}s | {l0_cps:>7.1} chunks/s | HVB2={:.2} KiB ({:.0} B/chunk)",
        l0_bytes as f64 / 1024.0,
        l0_bytes as f64 / l0_sample as f64
    );
    let est_l0_1024 = (disk_brick_count(1024, 1) as f64) / l0_cps;
    let est_l0_10000 = (disk_brick_count(10_000, 1) as f64) / l0_cps;
    println!(
        "L0 extrapolated: radius=1024 ({} ch) = {:.1} s ({:.1} min) | radius=10000 ({} ch) = {:.1} s ({:.1} hours)",
        disk_brick_count(1024, 1),
        est_l0_1024,
        est_l0_1024 / 60.0,
        disk_brick_count(10_000, 1),
        est_l0_10000,
        est_l0_10000 / 3600.0
    );

    Ok(())
}
