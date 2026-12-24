//! The renames a published SDK lists, on source as a mod wrote it.
use super::*;
use crate::native_mods::tests::{dir, write_bundle, A, B};

const LIST: &str = r#"
[[made_for.rename]]
from = "Machine"
to = "MachineWithFacing"
[[made_for.rename]]
from = "fn changed ( & self"
to = "fn changed_v2 ( & self"
"#;

/// A mod made for `A` with `source`, against an SDK with `list`: its source as it compiles, the
/// one its package keeps, and the mods said to be renamed.
fn built(name: &str, list: Option<&str>, source: &str) -> (String, String, Vec<String>) {
    let root = dir(name);
    let (package, api) = (root.join("greeter"), root.join("api"));
    write_bundle(&package, "greeter", source);
    fs::write(
        package.join("Cargo.toml"),
        "[package]\nname='greeter'\nversion='0.1.0'\n[dependencies]\nhorizon-mod-api={ path = '.horizon/sdk/api/crates/horizon-mod-api' }\n",
    )
    .unwrap();
    fs::create_dir_all(&api).unwrap();
    if let Some(list) = list {
        fs::write(api.join(FILE), list).unwrap();
    }
    let bundle = crate::native_mods::bundle_in(&package).unwrap().unwrap();
    let project = Project::read(&bundle).unwrap();
    // Left there by an earlier version of the mod.
    let stale = root.join("renamed/greeter/src/gone.rs");
    fs::create_dir_all(stale.parent().unwrap()).unwrap();
    fs::write(&stale, "").unwrap();
    let Sources {
        bundles,
        renamed: ids,
        ..
    } = sources(&[project], &api, &root.join("renamed")).unwrap();
    assert!(ids.is_empty() || !stale.exists(), "a copy starts fresh");
    let read = |dir: &Path| fs::read_to_string(dir.join("src/lib.rs")).unwrap();
    (read(&bundles[0].dir), read(&package), ids)
}

fn list(format: i64, pin: &str) -> String {
    format!("format = {format}\n[[made_for]]\nhorizon = \"{pin}\"\n{LIST}")
}

#[test]
fn whole_tokens_get_their_new_name_on_their_own_line_and_the_package_stays() {
    let source = "// Machine é\nuse mod_api::{Machine, Machines};\nconst A: &str = \"Machine\";\n\
                  impl Part for B {\n    fn changed(\n        &self,\n    ) { level.changed(); m!(Machine { x }) }\n}\n";
    let (compiled, kept, ids) = built("renames-tokens", Some(&list(1, A)), source);
    assert_eq!(
        compiled,
        "// Machine é\nuse mod_api::{MachineWithFacing, Machines};\nconst A: &str = \"Machine\";\n\
         impl Part for B {\n    fn changed_v2(\n        &self,\n    ) { level.changed(); m!(Machine { x }) }\n}\n"
    );
    assert_eq!(kept, source);
    assert_eq!(ids, ["greeter"]);
}

#[test]
fn a_mod_the_list_is_not_for_compiles_as_it_was_written() {
    let source = "use mod_api::Machine;\n";
    for (case, list) in [
        ("another-build", Some(list(1, B))),
        ("later-format", Some(list(2, A))),
        ("no-list", None),
    ] {
        let (compiled, _, ids) = built(&format!("renames-{case}"), list.as_deref(), source);
        assert_eq!((compiled.as_str(), ids.len()), (source, 0), "{case}");
    }
}

/// A renamed call could otherwise reach the mod's own function of that name.
#[test]
fn a_mod_with_a_new_name_of_its_own_compiles_as_it_was_written() {
    let source = "use mod_api::Machine;\nstruct MachineWithFacing;\n";
    let (compiled, _, ids) = built("renames-taken", Some(&list(1, A)), source);
    assert_eq!((compiled.as_str(), ids.len()), (source, 0));
}

/// A variant, a field or a stringified word under another name would still compile and save another
/// key; a rename of punctuation would change what the code does.
#[test]
fn a_name_the_mod_means_itself_is_never_renamed() {
    for (case, own) in [
        ("variant", "enum Kind { Machine }\n"),
        ("field", "struct S { Machine: u8 }\n"),
        ("public", "pub struct Machine;\n"),
        ("stringified", "const K: &str = stringify!(Machine);\n"),
        (
            "own-macro",
            "macro_rules! key { ($n:ident) => { stringify!($n) } }\nfn f() { key!(Machine); }\n",
        ),
        ("module-below", "struct Machine;\nmod below;\n"),
    ] {
        let source = format!("use mod_api::Level;\n{own}");
        let (compiled, _, ids) = built(&format!("renames-own-{case}"), Some(&list(1, A)), &source);
        assert_eq!(
            (compiled.as_str(), ids.len()),
            (source.as_str(), 0),
            "{case}"
        );
    }
    // Only a macro known to keep code as code has a name inside it renamed, and only while the
    // mod hasn't given that macro name to something else.
    for (case, kept, own) in [
        ("renamed-import", true, "use std::stringify as key;\nfn f() { key!(Machine); }\n"),
        ("forwarding", true, "macro_rules! key { ($($t:tt)*) => { stringify!($($t)*) } }\nfn f() { key!(Machine); }\n"),
        ("taken-over", true, "use std::stringify as vec;\nfn f() { vec!(Machine); }\n"),
        ("nested", true, "fn f() { vec![stringify!(Machine)]; }\n"),
        ("standard", false, "fn f() { vec![Machine]; assert!(1 != 2); }\n"),
    ] {
        let source = format!("use mod_api::Level;\n{own}");
        let (compiled, _, _) = built(&format!("renames-macro-{case}"), Some(&list(1, A)), &source);
        assert_eq!(compiled == source, kept, "{case}: {compiled}");
    }
    // A private one stays; the SDK's, written as its path, still gets the new name.
    let source = "struct Machine;\nfn f(_: Machine) -> mod_api::Machine { loop {} }\n";
    let (compiled, _, _) = built("renames-private", Some(&list(1, A)), source);
    assert_eq!(
        compiled,
        "struct Machine;\nfn f(_: Machine) -> mod_api::MachineWithFacing { loop {} }\n"
    );
}

#[test]
fn a_row_may_change_names_only() {
    let root = dir("renames-punctuation");
    fs::create_dir_all(&root).unwrap();
    for (from, to) in [("a . b", "a :: b"), ("Machine", "Other//")] {
        let row = format!("[[made_for.rename]]\nfrom = \"{from}\"\nto = \"{to}\"\n");
        let text = format!("format = 1\n[[made_for]]\nhorizon = \"{A}\"\n{row}");
        fs::write(root.join(FILE), text).unwrap();
        assert!(read(&root, A).is_err(), "{to}");
    }
}

/// The list this SDK ships: every row can be read, and says why it is safe.
#[test]
fn the_shipped_list_is_read_whole() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/horizon-mod-vocab");
    let list: toml::Table = fs::read_to_string(folder.join(FILE))
        .unwrap()
        .parse()
        .unwrap();
    for made_for in list["made_for"].as_array().unwrap() {
        let rows = made_for["rename"].as_array().unwrap();
        let read = read(&folder, made_for["horizon"].as_str().unwrap()).unwrap();
        assert_eq!(read.len(), rows.len());
        for row in rows {
            assert!(
                row["why"].as_str().is_some_and(|why| why.len() > 20),
                "{row}"
            );
        }
    }
}
