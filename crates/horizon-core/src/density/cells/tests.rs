use super::*;
use crate::{noise::PerlinNoise, random::LegacyRandom};

const CHUNK: [i32; 3] = [16, 384, 16];
const SLAB: usize = 4 * 384 * 16;

fn noise(seed: i64) -> Arc<dyn DensitySampler> {
    Arc::new(NoiseSampler {
        noise: Arc::new(PerlinNoise::new(&mut LegacyRandom::new(seed))),
        xz_scale: 0.07,
        y_scale: 0.11,
    })
}

fn upscaled(seed: i64, cell: [i32; 3]) -> Arc<dyn DensitySampler> {
    let axes = cell.map(|cell_size| graph::UpscaleAxis {
        mode: graph::UpscaleMode::InterpolateLinear,
        cell_size,
    });
    let input = Arc::new(CachingDensitySampler::new(seed as usize, noise(seed)).unwrap());
    let sampler = UpscaleSampler::new(input, axes).unwrap();
    Arc::new(sampler.with_identity(1, seed as usize))
}

fn binary(
    left: Arc<dyn DensitySampler>,
    right: Arc<dyn DensitySampler>,
    operation: BinaryOp,
) -> Arc<dyn DensitySampler> {
    Arc::new(BinarySampler {
        left,
        right,
        operation,
    })
}

/// Shaped like the overworld's final density: a squeezed interpolation, the smaller of it and a
/// choice between a constant and three more interpolations, and the structures' beard.
fn terrain(cell: [i32; 3]) -> Arc<dyn DensitySampler> {
    let absolute = |seed| -> Arc<dyn DensitySampler> {
        Arc::new(UnarySampler {
            input: upscaled(seed, cell),
            operation: UnaryOp::Abs,
        })
    };
    let ridge = binary(
        absolute(3),
        absolute(4),
        BinaryOp::Maximum {
            right_max: f32::INFINITY,
        },
    );
    let choice = Arc::new(RangeChoiceSampler {
        input: upscaled(1, cell),
        min_inclusive: -1_000_000.0,
        max_exclusive: 0.0,
        when_in_range: Arc::new(ConstantSampler(64.0)),
        when_out_of_range: binary(upscaled(2, cell), ridge, BinaryOp::Add),
    });
    let squeezed = Arc::new(UnarySampler {
        input: upscaled(0, cell),
        operation: UnaryOp::Squeeze,
    });
    binary(
        binary(
            squeezed,
            choice,
            BinaryOp::Minimum {
                right_min: f32::NEG_INFINITY,
            },
        ),
        Arc::new(ContextBoundSampler::with_fallback(
            WorldField::Beardifier,
            Arc::new(ConstantSampler(0.0)),
        )),
        BinaryOp::Add,
    )
}

/// A house whose beard starts inside the chunk's second slab.
fn beard() -> WorldFields {
    let piece = RigidPiece {
        bounds: StructureBounds::new([-2, 62, 38], [6, 70, 45]).unwrap(),
        adjustment: TerrainAdjustment::BeardThin,
        ground_level_delta: 1,
    };
    let affected = StructureBounds::new([-10, 50, 30], [18, 82, 57]);
    WorldFields::default().with_field(
        WorldField::Beardifier,
        Arc::new(Beardifier::new(vec![piece], Vec::new(), affected)),
    )
}

fn assert_terrain_is_the_whole_volume(
    sampler: &dyn DensitySampler,
    fields: impl Fn() -> WorldFields,
    lattice: &[LatticeSamples],
    largest_buffer: usize,
) {
    let volume = DensityVolume::new(CHUNK, [-16, -64, 32], [1; 3]).unwrap();
    let context = || {
        let mut context = SamplerContext::cached().with_world_fields(fields());
        context.set_lattice(lattice.to_vec());
        context
    };
    let mut whole = context();
    let mut expected = vec![0.0; volume.size()];
    sampler
        .sample_volume(&mut whole, &mut expected, volume)
        .unwrap();
    assert!(expected.iter().any(|&value| value > 0.0));
    assert!(expected.iter().any(|&value| value < 0.0));

    let mut split = context();
    let mut actual = vec![f32::NAN; volume.size()];
    split
        .sample_terrain(sampler, &mut actual, volume, i32::MIN)
        .unwrap();
    assert!(split.tiles.is_none());
    for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "value {index}");
    }
    // A cache keeps its last volume for later single reads: it must be the same one.
    for (split, whole) in (split.caches.iter().flatten()).zip(whole.caches.iter().flatten()) {
        assert_eq!(split.volume, whole.volume);
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&split.buffer), bits(&whole.buffer));
    }
    let largest = split.scratch.iter().map(Vec::len).max().unwrap_or(0);
    assert_eq!(largest, largest_buffer);
}

#[test]
fn slabs_give_the_whole_volumes_bits_from_smaller_buffers() {
    let sampler = terrain([4, 8, 4]);
    assert_terrain_is_the_whole_volume(&*sampler, WorldFields::default, &[], SLAB);
    assert_terrain_is_the_whole_volume(&*sampler, beard, &[], SLAB);
    let wide = terrain([8, 4, 8]);
    assert_terrain_is_the_whole_volume(&*wide, beard, &[], 2 * SLAB);
}

#[test]
fn slabs_reuse_the_lattice_a_neighbour_captured() {
    // An interpolation reuses only a pointwise input's samples.
    let interpolation = InterpolatedSampler::new(noise(7), 4, 8)
        .unwrap()
        .with_identity(1, 7);
    // An upscale bounds no cell, so that the graph is not sampled for its signs only.
    let sum = binary(
        Arc::new(interpolation),
        upscaled(5, [4, 8, 4]),
        BinaryOp::Add,
    );
    let sampler = binary(sum, height_gradient(), BinaryOp::Add);
    let mut capture = SamplerContext::cached();
    capture.capture_lattice();
    let known = DensityVolume::new([4, 48, 4], [-16, -64, 32], [4, 8, 4]).unwrap();
    sampler
        .sample_volume(&mut capture, &mut vec![0.0; known.size()], known)
        .unwrap();
    let lattice = capture.take_lattice_capture();
    assert_eq!(lattice.len(), 1);
    let whole = |lattice: &[LatticeSamples]| {
        let volume = DensityVolume::new(CHUNK, [-16, -64, 32], [1; 3]).unwrap();
        let mut context = SamplerContext::cached();
        context.set_lattice(lattice.to_vec());
        let mut values = vec![0.0; volume.size()];
        sampler
            .sample_volume(&mut context, &mut values, volume)
            .unwrap();
        values.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let sampled = whole(&[]);
    assert!(
        whole(&lattice) == sampled,
        "the lattice changed the terrain"
    );
    assert_terrain_is_the_whole_volume(&*sampler, WorldFields::default, &lattice, SLAB);

    // Wrong samples show in the result, whole or in slabs: the lattice is read, not sampled again.
    let negated = [LatticeSamples {
        values: lattice[0].values.iter().map(|value| -value).collect(),
        ..lattice[0].clone()
    }];
    assert!(whole(&negated) != sampled, "the lattice was not used");
    assert_terrain_is_the_whole_volume(&*sampler, WorldFields::default, &negated, SLAB);
}

/// A right operand that is not one value everywhere, so that it is sampled into a buffer.
fn height_gradient() -> Arc<dyn DensitySampler> {
    Arc::new(GradientSampler::new(
        Axis::Y,
        TilingMode::ClampToEdge,
        -64,
        320,
        0.5,
        -0.5,
    ))
}

#[test]
fn graphs_that_need_the_whole_chunk_keep_it() {
    let whole = 4 * SLAB;
    // A cache outside the interpolations keeps the volume it was asked for.
    let cached: Arc<dyn DensitySampler> =
        Arc::new(CachingDensitySampler::new(40, upscaled(5, [4, 8, 4])).unwrap());
    let sampler = binary(cached, terrain([4, 8, 4]), BinaryOp::Add);
    assert_terrain_is_the_whole_volume(&*sampler, WorldFields::default, &[], whole);
    // Interpolations of two cell sizes have no slab in common.
    let sampler = binary(terrain([4, 8, 4]), terrain([8, 4, 8]), BinaryOp::Add);
    assert_terrain_is_the_whole_volume(&*sampler, WorldFields::default, &[], whole);
}

#[test]
fn nested_interpolations_keep_the_last_shared_lattice_for_later_reads() {
    // Bulk multiplication keeps NaN, scalar multiplication short-circuits on zero.
    let product = binary(
        Arc::new(ConstantSampler(0.0)),
        Arc::new(ConstantSampler(f32::NAN)),
        BinaryOp::Multiply,
    );
    let cache = Arc::new(CachingDensitySampler::new(0, product).unwrap());
    let nested = Arc::new(InterpolatedSampler::new(cache.clone(), 8, 4).unwrap());
    let choice = RangeChoiceSampler {
        input: Arc::new(GradientSampler::new(
            Axis::X,
            TilingMode::ClampToEdge,
            0,
            16,
            0.0,
            16.0,
        )),
        min_inclusive: 0.0,
        max_exclusive: 4.0,
        when_in_range: Arc::new(ConstantSampler(1.0)),
        when_out_of_range: Arc::new(InterpolatedSampler::new(nested, 4, 8).unwrap()),
    };
    let direct = Arc::new(InterpolatedSampler::new(cache.clone(), 4, 8).unwrap());
    let root = UnarySampler {
        input: binary(Arc::new(choice), direct, BinaryOp::Add),
        operation: UnaryOp::Log,
    };
    let volume = DensityVolume::new([16, 8, 16], [0; 3], [1; 3]).unwrap();
    let mut context = SamplerContext::cached();
    context
        .sample_terrain(&root, &mut vec![0.0; volume.size()], volume, i32::MIN)
        .unwrap();
    // Whole-volume order leaves the direct lattice last. Only it includes x=4.
    assert!(
        cache
            .sample_value(&mut context, [4, 0, 0])
            .unwrap()
            .is_nan()
    );
}
