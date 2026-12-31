//! `Shapes.faceShapeOccludes` for every pair of face shapes that can meet, on bits: joining the shapes pair by
//! pair takes hours once a mod brings thousands of them.
use super::{EMPTY, FULL};
use horizon_core::geometry::{Axis, ShapeError, ShapeOp, VoxelShape};

/// Coordinates of a joined shape closer than this may become one (`Shapes.EPSILON`, and some to spare).
const CLOSE: f64 = 2.0e-7;
/// The most 64-bit words the faces of one axis may take together: 8 MiB. Above it their pairs are joined one by one.
const MOST_WORDS: usize = 1 << 20;

/// `occludes[a * n + b]` for every two of the `n` `shapes` that can meet, given each cell's faces by direction. A face
/// only ever meets one that crosses the same axis (Down and Up, North and South, West and East); the rest stay false.
pub(super) fn table(
    shapes: &[VoxelShape],
    cells: impl Iterator<Item = [u16; 6]> + Clone,
) -> Result<Vec<bool>, ShapeError> {
    let n = shapes.len();
    let mut occludes = vec![false; n * n];
    for (pair, axis) in [1, 2, 0].into_iter().enumerate() {
        let faces = cells.clone().flat_map(|c| [c[2 * pair], c[2 * pair + 1]]);
        let mut ids: Vec<u16> = faces.filter(|&face| face != FULL).collect();
        ids.push(EMPTY);
        ids.sort_unstable();
        ids.dedup();
        cover(shapes, &ids, axis, &mut occludes)?;
    }
    // A full face covers any other.
    for other in 0..n {
        occludes[FULL as usize * n + other] = true;
        occludes[other * n + FULL as usize] = true;
    }
    Ok(occludes)
}

/// `Shapes.faceShapeOccludes`, as it is written: the two faces' union covers the whole square.
fn joined(a: &VoxelShape, b: &VoxelShape) -> Result<bool, ShapeError> {
    let union = a.join_unoptimized(b, ShapeOp::OR)?;
    Ok(!VoxelShape::block().join_is_not_empty(&union, ShapeOp::ONLY_FIRST)?)
}

fn sorted(mut edges: Vec<f64>) -> Vec<f64> {
    edges.sort_unstable_by(f64::total_cmp);
    edges.dedup();
    edges
}

/// A face's coordinates along `axis` and the square's own, ascending.
fn edges(shape: &VoxelShape, axis: Axis) -> Vec<f64> {
    let own = shape.coordinates(axis).iter().map(|c| c.clamp(0.0, 1.0));
    sorted(own.chain([0.0, 1.0]).collect())
}

/// Whether two different ones of these ascending coordinates are so close that a join may make them one.
fn close(edges: &[f64]) -> bool {
    edges.windows(2).any(|two| two[1] - two[0] < CLOSE)
}

/// Fill `occludes[a * n + b]` for every two of `ids`, the faces that cross `axis` (they fill the block along it):
/// true when the two together cover the whole square.
fn cover(
    shapes: &[VoxelShape],
    ids: &[u16],
    axis: usize,
    occludes: &mut [bool],
) -> Result<(), ShapeError> {
    let across = [(axis + 1) % 3, (axis + 2) % 3];
    let axes = across.map(|axis| Axis::ALL[axis]);
    let own: Vec<[Vec<f64>; 2]> = ids
        .iter()
        .map(|&id| axes.map(|axis| edges(&shapes[id as usize], axis)))
        .collect();
    let [us, vs] =
        [0, 1].map(|i| sorted(own.iter().flat_map(|own| own[i].iter().copied()).collect()));
    let (width, height) = (us.len() - 1, vs.len() - 1);
    let words = (width * height).div_ceil(64);
    let on_bits = words.saturating_mul(ids.len()) <= MOST_WORDS;
    // One bit per cell between neighbouring edges, set where the face does NOT reach. The bits past the last cell are
    // set in no face.
    let mut open = vec![!0u64; if on_bits { words * ids.len() } else { 0 }];
    let at =
        |edges: &[f64], value: f64| edges.partition_point(|&edge| edge < value.clamp(0.0, 1.0));
    for (&id, open) in ids.iter().zip(open.chunks_exact_mut(words)) {
        if width * height % 64 != 0 {
            open[words - 1] = (1 << (width * height % 64)) - 1;
        }
        for b in shapes[id as usize].boxes() {
            let (min, max) = (b.min_position().components(), b.max_position().components());
            for v in at(&vs, min[across[1]])..at(&vs, max[across[1]]) {
                for u in at(&us, min[across[0]])..at(&us, max[across[0]]) {
                    let cell = v * width + u;
                    open[cell / 64] &= !(1 << (cell % 64));
                }
            }
        }
    }
    // The bits tell edges apart that a join of two faces makes one. Only faces with an edge close to another's can
    // make such a pair, and only those pairs are looked at.
    let near = [&us, &vs].map(|all| {
        let mut near = vec![false; all.len()];
        for i in 1..all.len() {
            if all[i] - all[i - 1] < CLOSE {
                near[i - 1] = true;
                near[i] = true;
            }
        }
        near
    });
    let suspect: Vec<bool> = own
        .iter()
        .map(|own| {
            let is_near =
                |(i, all): (usize, &Vec<f64>)| own[i].iter().any(|&e| near[i][at(all, e)]);
            [&us, &vs].into_iter().enumerate().any(is_near)
        })
        .collect();
    let merges = |i: usize, j: usize| {
        let both = |side: usize| sorted([&own[i][side][..], &own[j][side][..]].concat());
        (suspect[i] || suspect[j]) && (close(&both(0)) || close(&both(1)))
    };
    let n = shapes.len();
    for i in 0..ids.len() {
        for j in i..ids.len() {
            let (a, b) = (ids[i] as usize, ids[j] as usize);
            let covered = if on_bits && !merges(i, j) {
                let of = |i: usize| &open[i * words..][..words];
                of(i).iter().zip(of(j)).all(|(a, b)| a & b == 0)
            } else {
                joined(&shapes[a], &shapes[b])?
            };
            occludes[a * n + b] = covered;
            occludes[b * n + a] = covered;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::geometry::Direction;

    /// Faces of shapes with edges on sixteenths and on thirds, some of them complements of others.
    fn shapes() -> Vec<VoxelShape> {
        let mut seed = 7u64;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let mut shapes = vec![VoxelShape::empty(), VoxelShape::block()];
        while shapes.len() < 60 {
            let mut shape = VoxelShape::empty();
            for _ in 0..=next(4) {
                let parts = if next(2) == 0 { 16 } else { 3 };
                let side = [0; 3].map(|_| {
                    let (a, b) = (next(parts), next(parts) + 1);
                    [a.min(b), a.max(b)].map(|x| x as f64 / parts as f64)
                });
                if side.iter().any(|[a, b]| a == b) {
                    continue;
                }
                // The box is the one filled cell of a grid with its own sides as edges.
                let coords = side.map(|[a, b]| vec![a, b]);
                let part = VoxelShape::from_grid(coords, &[true]).unwrap();
                shape = shape.join_unoptimized(&part, ShapeOp::OR).unwrap();
            }
            let rest = VoxelShape::block()
                .join_unoptimized(&shape, ShapeOp::ONLY_FIRST)
                .unwrap();
            shapes.extend([shape, rest]);
        }
        shapes
    }

    #[test]
    fn faces_cover_the_square_as_their_joined_shapes_do() {
        let block = VoxelShape::block();
        let mut faces = vec![VoxelShape::empty(), block.clone()];
        let cells: Vec<[u16; 6]> = shapes()
            .iter()
            .map(|shape| {
                Direction::ALL.map(|direction| {
                    let face = shape.face_shape(direction).unwrap();
                    if face.is_empty() {
                        EMPTY
                    } else if face.same_identity(&block) {
                        FULL
                    } else {
                        faces.push(face);
                        (faces.len() - 1) as u16
                    }
                })
            })
            .collect();
        let occludes = table(&faces, cells.iter().copied()).unwrap();
        let (mut covered, mut open) = (0, 0);
        for from in &cells {
            for to in &cells {
                for direction in 0..6 {
                    let (a, b) = (from[direction] as usize, to[direction ^ 1] as usize);
                    let union = faces[a].join_unoptimized(&faces[b], ShapeOp::OR).unwrap();
                    let expected = !block
                        .join_is_not_empty(&union, ShapeOp::ONLY_FIRST)
                        .unwrap();
                    assert_eq!(
                        occludes[a * faces.len() + b],
                        expected,
                        "{direction}: {a} {b}"
                    );
                    if expected { covered += 1 } else { open += 1 }
                }
            }
        }
        assert!(
            covered > 1000 && open > 1000,
            "{covered} covered, {open} open"
        );
    }

    /// Whether Y faces that span all of Z, with these X intervals, cover the square: the first with the second.
    fn first_two_cover(spans: &[[f64; 2]]) -> bool {
        let mut faces = vec![VoxelShape::empty(), VoxelShape::block()];
        for &[from, to] in spans {
            let coords = [vec![from, to], vec![0.0, 1.0], vec![0.0, 1.0]];
            faces.push(VoxelShape::from_grid(coords, &[true]).unwrap());
        }
        let cells: Vec<[u16; 6]> = (2..faces.len() as u16)
            .map(|id| [id, id, EMPTY, EMPTY, EMPTY, EMPTY])
            .collect();
        let occludes = table(&faces, cells.into_iter()).unwrap();
        let covered = occludes[2 * faces.len() + 3];
        assert_eq!(covered, joined(&faces[2], &faces[3]).unwrap());
        covered
    }

    #[test]
    fn a_third_face_changes_nothing_for_two_whose_edges_all_but_meet() {
        let two = [[0.0, 0.37], [0.370_000_075, 1.0]];
        assert!(first_two_cover(&two));
        for edge in [0.369_999_925, 0.370_000_037, 0.370_000_15] {
            assert!(first_two_cover(&[two[0], two[1], [0.0, edge]]), "{edge}");
        }
        assert!(!first_two_cover(&[[0.0, 0.37], [0.370_000_3, 1.0]]));
    }

    #[test]
    fn faces_with_too_many_edges_for_the_bits_are_joined() {
        // Each has edges of its own both ways, so the bits would take far more than their share.
        let mut faces = vec![VoxelShape::empty(), VoxelShape::block()];
        for i in 0..400 {
            let [x, z] = [0.3 + f64::from(i) * 0.001, 0.2 + f64::from(i) * 0.001_3];
            let coords = [
                vec![0.1 + x / 7.0, x + 0.2],
                vec![0.0, 1.0],
                vec![z / 9.0, z],
            ];
            faces.push(VoxelShape::from_grid(coords, &[true]).unwrap());
        }
        for [from, to] in [[0.0, 0.5], [0.5, 1.0]] {
            let coords = [vec![from, to], vec![0.0, 1.0], vec![0.0, 1.0]];
            faces.push(VoxelShape::from_grid(coords, &[true]).unwrap());
        }
        let n = faces.len();
        let cells = (2..n as u16).map(|id| [id, id, EMPTY, EMPTY, EMPTY, EMPTY]);
        let occludes = table(&faces, cells).unwrap();
        assert!(occludes[(n - 2) * n + n - 1] && occludes[(n - 1) * n + n - 2]);
        assert!(!occludes[2 * n + 3] && !occludes[(n - 2) * n + 2]);
    }
}
