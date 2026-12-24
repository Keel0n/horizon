use super::*;

#[test]
fn filter_sections_match_each_browse_context() {
    let registry = FilterSections {
        tags: true,
        ..FilterSections::default()
    };
    let external = FilterSections {
        loader: true,
        game_version: true,
        environment: true,
        ..FilterSections::default()
    };
    for everything in [false, true] {
        let grouped = FilterSections {
            group_categories: true,
            ..FilterSections::default()
        };
        let resource_packs = FilterSections {
            game_version: everything,
            hide_modded: !everything,
            ..grouped
        };
        let data_packs = FilterSections {
            game_version: everything,
            ..FilterSections::default()
        };
        let java_mods = FilterSections {
            environment: true,
            ..FilterSections::default()
        };
        for (kind, modrinth, java_instance) in [
            (PackKind::Mod, &external, &java_mods),
            (PackKind::Modpack, &external, &FilterSections::default()),
            (PackKind::ResourcePack, &resource_packs, &grouped),
            (PackKind::Shader, &grouped, &FilterSections::default()),
            (PackKind::DataPack, &data_packs, &FilterSections::default()),
        ] {
            for (source, horizon, java_instance) in [
                (SourceId::Horizon, &registry, &registry),
                (SourceId::Modrinth, modrinth, java_instance),
                (SourceId::CurseForge, &external, java_instance),
            ] {
                for (java, expected) in [(false, horizon), (true, java_instance)] {
                    assert_eq!(
                        &FilterSections::for_browse(source, kind, java, everything),
                        expected,
                        "{source:?} {kind:?}, Java={java}, Show everything={everything}"
                    );
                }
            }
        }
    }
}

/// A project as the installed list keeps it: no versions, no loaders.
fn kept(source: SourceId, kind: PackKind) -> Project {
    Project {
        source,
        id: "a".into(),
        slug: "a".into(),
        title: "A".into(),
        summary: String::new(),
        author: String::new(),
        downloads: 0,
        page: String::new(),
        icon: None,
        license: String::new(),
        kind,
        game_versions: Vec::new(),
        loaders: Vec::new(),
        built_for: None,
        blocked: None,
    }
}

#[test]
fn reopening_the_same_project_rejects_the_old_versions_response() {
    let project = kept(SourceId::Modrinth, PackKind::ResourcePack);
    let mut browse = Browse {
        open: Some(Opened::new(project.clone(), 1, true)),
        ..Browse::default()
    };
    browse.open = Some(Opened::new(project, 2, true));
    browse.load_versions(2, Ok(Vec::new()));
    browse.load_versions(1, Err("stale response".into()));
    assert!(matches!(browse.open.unwrap().versions, Some(Ok(_))));
}

/// A page's parts, in the order they arrive.
fn load(source: Option<Box<dyn browser::Source>>, project: Project) -> Vec<Loaded> {
    let parts = std::cell::RefCell::new(Vec::new());
    let page = PageRequest {
        request: 1,
        looked_up: false,
        needs_review: false,
        everything: false,
    };
    page.load(source, project, &|part| parts.borrow_mut().push(part));
    parts.into_inner()
}

/// The registry's answer for a mod this game plays.
struct Answers;
impl browser::Source for Answers {
    fn id(&self) -> SourceId {
        SourceId::Horizon
    }
    fn search(&self, _: &browser::Query) -> Result<Vec<Project>, String> {
        Err("no search".into())
    }
    fn project(&self, id: &str) -> Result<Project, String> {
        Ok(Project {
            id: id.into(),
            game_versions: vec![browser::GAME.into()],
            loaders: vec![browser::horizon::LOADER.into()],
            ..kept(SourceId::Horizon, PackKind::Mod)
        })
    }
    fn versions(&self, _: &Project) -> Result<Vec<Version>, String> {
        Ok(Vec::new())
    }
}

/// An installed Horizon mod keeps no versions or loaders, which read as a mod that can't run: its
/// page waits for the registry's answer before it says so.
#[test]
fn an_installed_mod_is_judged_by_what_its_source_answers() {
    let project = kept(SourceId::Horizon, PackKind::Mod);
    assert!(!project.support().installable());
    let mut browse = Browse {
        open: Some(Opened::new(project.clone(), 1, false)),
        ..Browse::default()
    };
    assert!(!browse.looked_up());
    for part in load(Some(Box::new(Answers)), project) {
        if let Loaded::Project(request, project) = part {
            assert!(browse.load_project(request, *project));
        }
    }
    assert!(browse.looked_up());
    assert_eq!(browse.open.unwrap().project.support(), Support::Works);
}

/// CurseForge has no source here: its page says so in every part instead of loading for ever.
#[test]
fn a_page_without_a_source_ends_in_an_error() {
    let project = kept(SourceId::CurseForge, PackKind::Mod);
    let parts = load(browser::source(SourceId::CurseForge), project);
    assert!(matches!(
        &parts[..],
        [
            Loaded::Details((SourceId::CurseForge, _), Err(_)),
            Loaded::Versions(1, Err(_))
        ]
    ));
}
