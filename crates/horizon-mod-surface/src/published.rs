//! The types a published SDK lets mods write out in full keep their field and variant sets
//! (`docs/design/mod-api/struct-kinds.md`).
use crate::diff::{ChangeKind, Class, container, diff};
use crate::{Surface, Type, TypeKind, leaf};
use std::collections::{BTreeMap, BTreeSet};

/// Something mods of a published SDK use that is gone or has another form.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Break {
    /// The item, as a change note names it.
    pub id: String,
    /// The public path that is gone, when the item itself is still there.
    pub path: Option<String>,
}

/// What the head `new` breaks of the SDK `published` that its base `old` still kept, with what
/// happened to it. The mods made with that SDK compiled on the base and don't any more. What the
/// base had broken already is no fault of the head.
pub fn newly_broken(published: &Surface, old: &Surface, new: &Surface) -> BTreeMap<Break, String> {
    let before = breaks(published, old);
    let mut now = breaks(published, new);
    // A change that brings back a part of what the base had dropped doesn't break the rest.
    let had: BTreeSet<&str> = old.entries().map(|(id, _)| id).collect();
    let paths = public_paths(old);
    now.retain(|broken, _| {
        let whole = container(&broken.id).unwrap_or_else(|| broken.id.clone());
        let kept = match &broken.path {
            Some(path) => paths.get(&*broken.id).is_some_and(|p| p.contains(path)),
            None => had.contains(&*whole),
        };
        kept && !before.contains_key(broken)
    });
    now
}

/// What of `published` a mod can use that `now` lacks or has in another form.
fn breaks(published: &Surface, now: &Surface) -> BTreeMap<Break, String> {
    let item = |id: String| Break { id, path: None };
    let had: BTreeSet<&str> = published.entries().map(|(id, _)| id).collect();
    let mut broken = BTreeMap::new();
    for change in diff(published, now).changes {
        let gone = change.kind == ChangeKind::Removed;
        // A method that moved to a supertrait is gone for a call written by trait path.
        if change.class != Class::Breaking && !gone {
            continue;
        }
        let what = match change.class {
            Class::Breaking if gone => "is gone".to_owned(),
            _ => change.what.join("; "),
        };
        // A container's change has its members' in it: each is a break of its own.
        let members = change.members.into_iter().filter(|id| had.contains(&**id));
        broken.extend(members.map(|id| (item(id), what.clone())));
        broken.insert(item(change.id), what);
    }
    let shapes = broken_shapes(published, now).into_iter();
    broken.extend(shapes.map(|(id, what)| (item(id), what.to_owned())));
    let paths = public_paths(now);
    for (id, was) in public_paths(published) {
        let Some(kept) = paths.get(id) else { continue };
        for path in was.iter().filter(|path| !kept.contains(path)) {
            let what = format!("`mod_api::{path}` is no longer exported");
            let (id, path) = (id.to_owned(), Some(path.clone()));
            broken.insert(Break { id, path }, what);
        }
    }
    broken
}

/// The public paths of every item that has some, by id.
fn public_paths(surface: &Surface) -> BTreeMap<&str, &[String]> {
    let functions = surface.handles.iter().chain(&surface.functions);
    (surface.traits.iter().map(|r| (&*r.id, &*r.paths)))
        .chain(functions.map(|r| (&*r.id, &*r.paths)))
        .chain(surface.macros.iter().map(|r| (&*r.id, &*r.paths)))
        .chain(surface.types.iter().map(|r| (&*r.id, &*r.paths)))
        .collect()
}

/// Whether the change notes that say why published mods lose something ([`breaks_published`])
/// name `id` among their `ids`. A note for a whole item covers its members only when the item is
/// gone from `new`, and what no surface lists, which no note can name.
///
/// [`breaks_published`]: crate::diff::Note::breaks_published
pub fn explained(ids: &BTreeSet<String>, id: &str, old: &Surface, new: &Surface) -> bool {
    if ids.contains(id) {
        return true;
    }
    let lists = |surface: &Surface, id: &str| surface.entries().any(|(entry, _)| entry == id);
    container(id).is_some_and(|owner| {
        ids.contains(&owner) && (!lists(new, &owner) || !(lists(old, id) || lists(new, id)))
    })
}

/// What in `new` breaks a literal or a `match` written for the SDK `published`: (the id of the
/// field, variant or type, what happened to it), by id. An event type, which mods only receive,
/// may gain fields, and so may a `#[non_exhaustive]` type. A type that is gone or an enum's lost
/// variant is a breaking change of its own ([`crate::diff`]).
pub fn broken_shapes(published: &Surface, new: &Surface) -> Vec<(String, &'static str)> {
    // A hook's refs name the event type its method passes.
    let events: BTreeSet<&str> = (published.hooks.iter().chain(&new.hooks))
        .flat_map(|hook| &hook.contract.refs)
        .map(String::as_str)
        .filter(|id| id.starts_with("type:") && id.ends_with("Event"))
        .collect();
    let mut broken = Vec::new();
    for was in &published.types {
        if !was.contract.constructible || events.contains(was.id.as_str()) {
            continue;
        }
        let Ok(at) = new.types.binary_search_by(|t| t.id.cmp(&was.id)) else {
            continue;
        };
        let now = &new.types[at];
        let (before, after) = (members(was), members(now));
        let mut found: Vec<_> = (after.difference(&before))
            .map(|name| (format!("{}.{name}", was.id), "is new"))
            .collect();
        if was.contract.kind != TypeKind::Enum {
            found.extend(
                (before.difference(&after)).map(|name| (format!("{}.{name}", was.id), "is gone")),
            );
            if !now.contract.constructible {
                found.push((was.id.clone(), "can no longer be written as a literal"));
            } else if found.is_empty()
                && was.fields_hash != now.fields_hash
                && visible(was) == visible(now)
            {
                found.push((was.id.clone(), "gained or lost a `#[doc(hidden)]` field"));
            }
        }
        broken.extend(found);
    }
    broken.sort();
    broken
}

/// The names of its fields and variants. `#[doc(hidden)]` ones have no record; an exhaustive enum's
/// contract lists its hidden variants too (`Name`, `Name(A)`, `Name { a: A }`).
fn members(ty: &Type) -> BTreeSet<&str> {
    let listed =
        (ty.contract.members.iter()).map(|m| m.split(['(', '{']).next().unwrap_or(m).trim_end());
    (ty.fields.iter().map(|f| leaf(&f.id)))
        .chain(ty.variants.iter().map(|v| leaf(&v.id)))
        .chain(listed)
        .collect()
}

/// Its recorded fields and their types, in any order.
fn visible(ty: &Type) -> BTreeSet<(&str, &str)> {
    (ty.fields.iter())
        .map(|f| (f.id.as_str(), f.hash.as_str()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    struct Shape<'a> {
        name: &'a str,
        kind: TypeKind,
        open: bool,
        members: &'a [&'a str],
        /// Of the exporter's: over `#[doc(hidden)]` fields too.
        hidden: &'a str,
    }

    fn surface(shapes: &[Shape<'_>]) -> Surface {
        let types = shapes.iter().map(|s| {
            let id = format!("type:{}", s.name);
            let member = |name: &&str| format!("{id}.{name}");
            let is_enum = s.kind == TypeKind::Enum;
            let (fields, variants) = if is_enum {
                (&[][..], s.members)
            } else {
                (s.members, &[][..])
            };
            let mut ty = Type::new(
                id.clone(),
                "",
                None,
                TypeContract {
                    kind: s.kind,
                    generics: String::new(),
                    wire: false,
                    wire_form: None,
                    constructible: s.open,
                    non_exhaustive: !s.open,
                    target: None,
                    members: vec![],
                    refs: vec![],
                },
                (fields.iter())
                    .map(|f| {
                        Field::new(
                            member(f),
                            "",
                            FieldContract {
                                ty: (*f).into(),
                                refs: vec![],
                            },
                        )
                    })
                    .collect(),
                (variants.iter())
                    .map(|v| {
                        Variant::new(
                            member(v),
                            "",
                            VariantContract {
                                fields: vec![],
                                named: false,
                                refs: vec![],
                            },
                        )
                    })
                    .collect(),
            );
            if !s.hidden.is_empty() {
                ty.fields_hash = Some(s.hidden.to_owned());
            }
            ty
        });
        let hook = Hook::new(
            "hook:heal",
            "",
            HookEngine::default(),
            Counterparts::default(),
            serde_json::from_value(serde_json::json!({
                "version": 1, "side": "both", "contract": "listen", "arguments": [], "refs": ["type:HealEvent"]
            }))
            .unwrap(),
        );
        Surface::new(
            vec![hook],
            vec![],
            vec![],
            vec![],
            vec![],
            types.collect(),
            vec![],
            vec![],
        )
    }

    /// A surface with one function, exported at `paths`.
    fn exported(paths: &[&str]) -> Surface {
        let contract = FunctionContract {
            signature: "fn give()".into(),
            impl_generics: String::new(),
            wasm: true,
            refs: vec![],
        };
        let mut function = Function::new("fn:give", "", contract);
        function.paths = paths.iter().map(|path| (*path).to_owned()).collect();
        Surface::new(
            vec![],
            vec![],
            vec![],
            vec![function],
            vec![],
            vec![],
            vec![],
            vec![],
        )
    }

    #[test]
    fn a_public_path_that_goes_breaks_the_mods_that_name_it() {
        let published = exported(&["give", "items::give", "old::give"]);
        // The base has dropped `old` already.
        let base = exported(&["give", "items::give"]);
        let broken = newly_broken(&published, &base, &exported(&["give", "new::give"]));
        let paths: Vec<_> = broken.keys().map(|b| (&*b.id, b.path.as_deref())).collect();
        assert_eq!(paths, [("fn:give", Some("items::give"))]);
    }

    #[test]
    fn bringing_back_a_part_of_what_was_gone_breaks_nothing() {
        let none = surface(&[]);
        let published = exported(&["give", "items::give"]);
        assert!(newly_broken(&published, &none, &exported(&["give"])).is_empty());
        let screen = |members| {
            surface(&[Shape {
                name: "Screen",
                kind: TypeKind::Struct,
                open: true,
                members,
                hidden: "",
            }])
        };
        let (published, back) = (screen(&["a", "b"]), screen(&["a", "c"]));
        assert!(newly_broken(&published, &none, &back).is_empty());
        assert!(!newly_broken(&published, &published, &back).is_empty());
    }

    #[test]
    fn a_note_covers_what_it_names_and_the_members_of_what_is_gone() {
        let screen = |members| {
            surface(&[Shape {
                name: "Screen",
                kind: TypeKind::Struct,
                open: true,
                members,
                hidden: "",
            }])
        };
        let (old, less) = (screen(&["a", "b"]), screen(&["a"]));
        let covers = |note: &str, new: &Surface| {
            explained(
                &BTreeSet::from([note.to_owned()]),
                "type:Screen.b",
                &old,
                new,
            )
        };
        assert!(covers("type:Screen.b", &less));
        assert!(!covers("type:Screen", &less));
        assert!(!covers("type:Screen.a", &less));
        assert!(covers("type:Screen", &surface(&[])));
    }

    #[test]
    fn a_type_mods_write_out_keeps_its_members() {
        let shape = |name, kind, open, members, hidden| Shape {
            name,
            kind,
            open,
            members,
            hidden,
        };
        use TypeKind::{Enum, Struct};
        let published = surface(&[
            shape("Closed", Struct, true, &["a"], ""),
            shape("Gains", Struct, true, &["a"], ""),
            shape("Grows", Struct, false, &["a"], ""),
            shape("GrowsEnum", Enum, false, &["A"], ""),
            shape("HealEvent", Struct, true, &["a"], ""),
            shape("Hides", Struct, true, &["a"], "1"),
            shape("Kind", Enum, true, &["A"], ""),
            shape("Moves", Struct, true, &["a", "b"], "1"),
            shape("Renames", Struct, true, &["a", "b"], ""),
            shape("Same", Struct, true, &["a"], ""),
        ]);
        let new = surface(&[
            shape("Closed", Struct, false, &["a"], ""),
            shape("Gains", Struct, true, &["a", "b"], ""),
            shape("Grows", Struct, false, &["a", "b"], ""),
            shape("GrowsEnum", Enum, false, &["A", "B"], ""),
            shape("HealEvent", Struct, true, &["a", "b"], ""),
            shape("Hides", Struct, true, &["a"], "2"),
            shape("Kind", Enum, true, &["A", "B"], ""),
            shape("Moves", Struct, true, &["b", "a"], "2"),
            shape("NewType", Struct, true, &["a"], ""),
            shape("Renames", Struct, true, &["a", "c"], ""),
            shape("Same", Struct, true, &["a"], ""),
        ]);
        let found = broken_shapes(&published, &new);
        let found: Vec<_> = found
            .iter()
            .map(|(id, what)| (id.as_str(), *what))
            .collect();
        assert_eq!(
            found,
            [
                ("type:Closed", "can no longer be written as a literal"),
                ("type:Gains.b", "is new"),
                ("type:Hides", "gained or lost a `#[doc(hidden)]` field"),
                ("type:Kind.B", "is new"),
                ("type:Moves", "gained or lost a `#[doc(hidden)]` field"),
                ("type:Renames.b", "is gone"),
                ("type:Renames.c", "is new"),
            ]
        );
        assert!(broken_shapes(&published, &published).is_empty());

        // The exporter gives a hidden variant no record, only its place in the contract.
        let mut hidden = published.clone();
        let kind = (hidden.types.iter_mut())
            .find(|t| t.id == "type:Kind")
            .unwrap();
        kind.contract.members = vec!["A".into(), "Hidden(u32)".into()];
        assert_eq!(
            broken_shapes(&published, &hidden),
            [("type:Kind.Hidden".to_owned(), "is new")]
        );
    }
}
