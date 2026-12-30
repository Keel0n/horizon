//! The sky bound of a terrain density: a cheap function that is never below it, so that the rows
//! where the bound is negative at every lattice corner need none of the density's 3D noise.
use super::*;
use std::{cell::RefCell, hash::Hash};

/// A function on the lattice of interpolation corners. The density of a block between eight
/// corners is at or below the largest of the bound's values at the eight.
#[derive(Clone, Copy, Debug)]
pub struct SkyBound {
    pub function: FunctionId,
    /// The lattice's cell, `[x, y, z]`.
    pub cell: [i32; 3],
}

/// Where a function that is never below another holds.
#[derive(Clone, Copy, PartialEq)]
enum Holds {
    /// Everywhere, and it is this one value.
    Constant,
    /// At every point.
    Points,
    /// At the corners of cells of this size. A value between them is at or below the largest of
    /// its cell's corners, which a step that never falls as its input grows keeps. A sum of two
    /// such functions doesn't: it can be higher between two corners than at both.
    Corners([i32; 3]),
}

#[derive(Clone, Copy)]
struct Upper {
    id: FunctionId,
    holds: Holds,
}

/// The largest value a function at the corners may reach either way. Interpolating greater ones
/// rounds by an amount that is not small next to what [`SamplerContext::rows_below_sky`] leaves
/// for it.
const LARGEST: f32 = 1024.0;

impl DensityGraph {
    /// The sky bound of `density`, for a chunk with no world fields bound (no beardifier, no
    /// blending). None when the graph's shape gives no bound.
    pub fn sky_bound(&mut self, density: FunctionId) -> Option<SkyBound> {
        let upper = SkyBuilder {
            graph: self,
            axes: RefCell::default(),
            columns: RefCell::default(),
            ranges: RefCell::default(),
            uppers: HashMap::new(),
        }
        .upper(density)?;
        let Holds::Corners(cell) = upper.holds else {
            return None;
        };
        Some(SkyBound {
            function: upper.id,
            cell,
        })
    }
}

/// What is known of each function so far: definitions share their inputs, and a graph of a few
/// nodes can have millions of paths through them.
struct SkyBuilder<'g> {
    graph: &'g mut DensityGraph,
    axes: RefCell<HashMap<FunctionId, Option<u8>>>,
    columns: RefCell<HashMap<FunctionId, bool>>,
    ranges: RefCell<HashMap<FunctionId, Option<Interval>>>,
    uppers: HashMap<FunctionId, Option<Upper>>,
}

fn remembered<K: Copy + Eq + Hash, V: Copy>(
    memo: &RefCell<HashMap<K, V>>,
    key: K,
    compute: impl FnOnce() -> V,
) -> V {
    let known = memo.borrow().get(&key).copied();
    known.unwrap_or_else(|| {
        let value = compute();
        memo.borrow_mut().insert(key, value);
        value
    })
}

impl SkyBuilder<'_> {
    fn node(&self, id: FunctionId) -> Option<&GraphNode> {
        match &self.graph.entry(id).ok()?.definition {
            Definition::Node(node) => Some(node),
            _ => None,
        }
    }

    fn axes(&self, id: FunctionId) -> Option<u8> {
        remembered(&self.axes, id, || match self.node(id) {
            Some(node) => node_axes(node, false, |child| {
                self.axes(child).ok_or(CompileError::InvalidAxes)
            })
            .ok(),
            None => self.graph.domain_axes(id).ok(),
        })
    }

    /// Whether every value comes from constants, the height and functions of the column alone:
    /// no noise is read once per Y.
    fn reads_columns(&self, id: FunctionId) -> bool {
        remembered(&self.columns, id, || {
            if self.axes(id).is_some_and(|axes| axes & 2 == 0) {
                return true;
            }
            match self.node(id) {
                Some(GraphNode::Constant(_) | GraphNode::Gradient { .. }) => true,
                Some(
                    node @ (GraphNode::Reference { .. }
                    | GraphNode::Cache(_)
                    | GraphNode::Unary { .. }
                    | GraphNode::Binary { .. }
                    | GraphNode::Clamp { .. }
                    | GraphNode::Lerp { .. }),
                ) => (node.clone().children_mut().into_iter())
                    .all(|child| self.reads_columns(*child)),
                _ => false,
            }
        })
    }

    /// [`DensityGraph::range`] of a chunk with no world fields bound.
    fn range(&self, id: FunctionId) -> Option<Interval> {
        remembered(&self.ranges, id, || match self.node(id) {
            Some(GraphNode::WorldField(field)) => Interval::exact(field.fallback()).ok(),
            Some(node) => (self.graph)
                .node_range(node, |id| {
                    self.range(id).ok_or(CompileError::InvalidIntervals)
                })
                .ok(),
            None => self.graph.range(id).ok(),
        })
    }

    fn insert(&mut self, node: GraphNode, holds: Holds) -> Option<Upper> {
        let id = self.graph.insert(node).ok()?;
        Some(Upper { id, holds })
    }

    fn constant(&mut self, value: f32) -> Option<Upper> {
        if value.is_nan() {
            return None;
        }
        self.insert(GraphNode::Constant(value), Holds::Constant)
    }

    /// The largest value `id` can have, as a constant.
    fn largest(&mut self, id: FunctionId) -> Option<Upper> {
        let max = self.range(id)?.max();
        self.constant(max)
    }

    fn upper(&mut self, id: FunctionId) -> Option<Upper> {
        if let Some(known) = self.uppers.get(&id) {
            return *known;
        }
        let mut upper = self.new_upper(id);
        if matches!(upper, Some(upper) if matches!(upper.holds, Holds::Corners(_)))
            && self.small(id).is_none()
        {
            upper = None;
        }
        self.uppers.insert(id, upper);
        upper
    }

    fn new_upper(&mut self, id: FunctionId) -> Option<Upper> {
        if self.reads_columns(id) {
            let holds = match self.node(id) {
                Some(GraphNode::Constant(_)) => Holds::Constant,
                _ => Holds::Points,
            };
            return Some(Upper { id, holds });
        }
        match self.node(id)?.clone() {
            GraphNode::Cache(input) => {
                let input = self.upper(input)?;
                self.insert(GraphNode::Cache(input.id), input.holds)
            }
            GraphNode::Reference { input, .. }
            // Without a blender the density passes through.
            | GraphNode::BlendDensity(input) => self.upper(input),
            // The caller has no beardifier.
            GraphNode::WorldField(WorldField::Beardifier) => self.constant(0.0),
            GraphNode::Noise { .. }
            | GraphNode::BlendedNoise(_)
            | GraphNode::IntervalSelect { .. } => self.largest(id),
            GraphNode::Unary { kind, input } => match kind {
                // These never fall as their input grows.
                GraphUnary::Cube
                | GraphUnary::HalfNegative
                | GraphUnary::QuarterNegative
                | GraphUnary::Squeeze => {
                    let input = self.upper(input)?;
                    self.insert(GraphNode::Unary { kind, input: input.id }, input.holds)
                }
                _ => self.largest(id),
            },
            GraphNode::Clamp { input, min, max } => {
                let input = self.upper(input)?;
                self.insert(GraphNode::Clamp { input: input.id, min, max }, input.holds)
            }
            GraphNode::Binary { kind, left, right } => self.binary(kind, left, right),
            GraphNode::Lerp { alpha, first, second } => {
                let range = self.range(alpha)?;
                let (first, second) = (self.upper(first)?, self.upper(second)?);
                let points = [first, second].iter().all(|side| {
                    matches!(side.holds, Holds::Constant | Holds::Points)
                });
                if !points || !self.reads_columns(alpha) || range.min() < 0.0 || range.max() > 1.0 {
                    return None;
                }
                self.insert(
                    GraphNode::Lerp { alpha, first: first.id, second: second.id },
                    Holds::Points,
                )
            }
            // In range for every input at or below a bound under `max`: `inside` is what it gives.
            GraphNode::Choice { input, min, max, inside, outside } => {
                if self.range(input)?.min() < min {
                    return None;
                }
                let input = self.upper(input)?;
                let inside_upper = self.upper(inside)?;
                // Out of the range by the bound alone, it can still give `inside`.
                let either = self.range(inside)?.max().max(self.range(outside)?.max());
                let outside = self.constant(either)?;
                self.insert(
                    GraphNode::Choice {
                        input: input.id,
                        min: f32::MIN,
                        max: max - max.abs() * 1e-3 - 1e-3,
                        inside: inside_upper.id,
                        outside: outside.id,
                    },
                    largest_corner(input, inside_upper)?,
                )
            }
            GraphNode::Upscale { input, axes } => {
                if axes.iter().any(|axis| axis.mode != UpscaleMode::InterpolateLinear) {
                    return None;
                }
                self.at_corners(input, axes.map(|axis| axis.cell_size))
            }
            GraphNode::Interpolated { input, xz, y } => self.at_corners(input, [xz, y, xz]),
            _ => None,
        }
    }

    /// None when `id` can be further from 0 than [`LARGEST`].
    fn small(&self, id: FunctionId) -> Option<()> {
        let range = self.range(id)?;
        (range.min() >= -LARGEST && range.max() <= LARGEST).then_some(())
    }

    fn at_corners(&mut self, input_id: FunctionId, cell: [i32; 3]) -> Option<Upper> {
        let input = self.upper(input_id)?;
        let holds = match input.holds {
            Holds::Corners(_) => return None,
            Holds::Constant => Holds::Constant,
            Holds::Points => {
                self.small(input_id)?;
                Holds::Corners(cell)
            }
        };
        Some(Upper { holds, ..input })
    }

    fn binary(&mut self, kind: GraphBinary, left: FunctionId, right: FunctionId) -> Option<Upper> {
        match kind {
            GraphBinary::Add => {
                let (left, right) = (self.upper(left)?, self.upper(right)?);
                let holds = match (left.holds, right.holds) {
                    (holds, Holds::Constant) | (Holds::Constant, holds) => holds,
                    (Holds::Points, Holds::Points) => Holds::Points,
                    _ => return None,
                };
                self.insert(
                    GraphNode::Binary {
                        kind,
                        left: left.id,
                        right: right.id,
                    },
                    holds,
                )
            }
            GraphBinary::Maximum => {
                let (left, right) = (self.upper(left)?, self.upper(right)?);
                let holds = largest_corner(left, right)?;
                self.insert(
                    GraphNode::Binary {
                        kind,
                        left: left.id,
                        right: right.id,
                    },
                    holds,
                )
            }
            // One side is enough. A constant one says nothing about the height.
            GraphBinary::Minimum => {
                let (left, right) = (self.upper(left), self.upper(right));
                let useful =
                    |side: &Option<Upper>| side.filter(|side| side.holds != Holds::Constant);
                useful(&left).or(useful(&right)).or(left).or(right)
            }
            GraphBinary::Multiply => {
                let positive = |id| {
                    matches!(
                        self.graph.resolve_references(id),
                        Ok(Some(GraphNode::Constant(value))) if *value >= 0.0
                    )
                };
                let (input, factor) = if positive(right) {
                    (left, right)
                } else if positive(left) {
                    (right, left)
                } else {
                    let max = self.range(left)?.multiply_range(self.range(right)?).max();
                    return self.constant(max);
                };
                let input = self.upper(input)?;
                self.insert(
                    GraphNode::Binary {
                        kind,
                        left: input.id,
                        right: factor,
                    },
                    input.holds,
                )
            }
            GraphBinary::Subtract | GraphBinary::Divide => None,
        }
    }
}

/// Where a function holds that at each point is one of `left` and `right`, or above both: the
/// largest corner of the two bounds each of them.
fn largest_corner(left: Upper, right: Upper) -> Option<Holds> {
    match (left.holds, right.holds) {
        (holds, Holds::Constant) | (Holds::Constant, holds) => Some(holds),
        (left, right) => (left == right).then_some(left),
    }
}
