use super::{After, Level};

fn changed(level: &Level) -> Vec<(i32, i32, i32)> {
    level
        .after
        .iter()
        .map(|after| match after {
            After::Changed(pos) => *pos,
            _ => unreachable!("only `Changed` is staged here"),
        })
        .collect()
}

fn with_staged() -> Level {
    let mut level = Level::default();
    level.after.push(After::Changed((0, 0, 0)));
    level.staged.borrow_mut().push(After::Changed((1, 0, 0)));
    level.staged.borrow_mut().push(After::Changed((2, 0, 0)));
    level
}

#[test]
fn what_a_shared_host_staged_follows_the_commit_in_order() {
    let mut level = with_staged();
    level.settle_staged(true);
    assert_eq!(changed(&level), [(0, 0, 0), (1, 0, 0), (2, 0, 0)]);
}

#[test]
fn what_a_shared_host_staged_is_dropped_by_an_abort() {
    let mut level = with_staged();
    level.settle_staged(false);
    assert_eq!(changed(&level), [(0, 0, 0)]);
    // Nothing is left to run at a later close either.
    level.settle_staged(true);
    assert_eq!(changed(&level), [(0, 0, 0)]);
}

#[test]
fn nested_block_entity_journal_routes_only_to_same_dimension_ancestor() {
    use super::super::Dim;
    use super::{Kept, merge_block_entity_journal};
    use horizon_client::world::BlockEntityExtras;
    use horizon_client_render::block_entities::TickerRegistration;
    use horizon_core::provenance::StackId;
    use std::collections::{HashMap, HashSet};

    let pos = (0, 64, 0);
    let dummy_kept = || Kept {
        entity: None,
        generation: Some(1),
        attachments: None,
        hopper: None,
        name: None,
        extras: BlockEntityExtras::default(),
        stack_id: StackId::NONE,
        gateway: None,
        ticker: TickerRegistration::default(),
        block: super::BlockStateId(0),
    };

    // Without a same-dimension ancestor, Nether block-entity removals stay out of Overworld
    // and are returned to commit in Nether immediately.
    let mut stack = vec![Level {
        dimension: Some(Dim::Overworld),
        ..Level::default()
    }];
    let committed = merge_block_entity_journal(
        &mut stack,
        Some(Dim::Nether),
        HashMap::new(),
        HashMap::from([(pos, dummy_kept())]),
        HashSet::from([pos]),
        HashSet::new(),
    );
    assert!(
        committed.is_some_and(|(kept, removed)| kept.contains_key(&pos) && removed.contains(&pos))
    );
    assert!(stack[0].removed_block_entities.is_empty());
    assert!(stack[0].block_entities.is_empty());

    // With an enclosing Nether ancestor behind an Overworld transaction, the Nether removal
    // routes to the Nether ancestor and skips the foreign Overworld transaction.
    let mut stack = vec![
        Level {
            dimension: Some(Dim::Nether),
            ..Level::default()
        },
        Level {
            dimension: Some(Dim::Overworld),
            ..Level::default()
        },
    ];
    let committed = merge_block_entity_journal(
        &mut stack,
        Some(Dim::Nether),
        HashMap::new(),
        HashMap::from([(pos, dummy_kept())]),
        HashSet::from([pos]),
        HashSet::new(),
    );
    assert!(committed.is_none());
    assert!(stack[0].removed_block_entities.contains(&pos));
    assert!(stack[0].block_entities.contains_key(&pos));
    assert!(stack[1].removed_block_entities.is_empty());
    assert!(stack[1].block_entities.is_empty());
}
