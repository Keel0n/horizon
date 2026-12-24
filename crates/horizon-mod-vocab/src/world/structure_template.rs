//! Plain-data structure-template snapshots and transforms.
use crate::{BlockState, Compound};

/// Rotation of a template about its origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub enum StructureRotation {
    /// No rotation.
    None,
    /// A clockwise quarter turn.
    Clockwise90,
    /// A half turn.
    Clockwise180,
    /// A counterclockwise quarter turn.
    Counterclockwise90,
}

/// Mirror applied before rotating a template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub enum StructureMirror {
    /// No mirror.
    None,
    /// Mirror north and south.
    LeftRight,
    /// Mirror east and west.
    FrontBack,
}

/// The transformed template size, blocks in vanilla placement order, and entities.
#[derive(Clone, Debug, PartialEq, Default)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub struct StructureTemplateSnapshot {
    /// Size after rotation.
    pub size: [i32; 3],
    /// Blocks in vanilla placement order.
    pub blocks: Vec<StructureTemplateBlock>,
    /// The saved data of each entity placing the template would load, in the template's order:
    /// `Pos`, `Rotation` and a hanging entity's block and facing moved with it, without a `UUID`.
    #[wire(since = 5, absent = Vec::new())]
    pub entities: Vec<Compound>,
}

/// A transformed block and its optional block-entity data.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub struct StructureTemplateBlock {
    /// Position in the level.
    pub pos: [i32; 3],
    /// Owned state, including properties, after mirroring and rotation.
    /// An unavailable mapping refuses the entire template snapshot.
    pub state: BlockState,
    /// Saved block-entity data, without its position.
    pub nbt: Option<Compound>,
}

impl StructureTemplateSnapshot {
    /// Build a snapshot from its size and blocks, without entities.
    pub fn new(size: [i32; 3], blocks: Vec<StructureTemplateBlock>) -> Self {
        Self {
            size,
            blocks,
            entities: Vec::new(),
        }
    }
}

impl StructureTemplateBlock {
    /// Build a block snapshot.
    pub fn new(pos: [i32; 3], state: BlockState, nbt: Option<Compound>) -> Self {
        Self { pos, state, nbt }
    }
}
