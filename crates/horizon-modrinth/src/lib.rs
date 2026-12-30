//! Address-free, transport-agnostic Modrinth v2 API helpers: percent-encoding, URL builders,
//! direct `#slug` / `#id` query parsing, and JSON parsers for search hits, projects, versions,
//! files, dependencies, and team members.
//!
//! Callers pass the API/site base URLs (from `horizon-addresses` in Horizon-layer crates) and
//! perform HTTP requests with their own transport and proxy policy.
use serde_json::{Value, json};

/// Percent-encoding for a query value or a path segment (RFC 3986 unreserved set kept as-is).
pub fn encode(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    const fn plain(b: u8) -> bool {
        matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~')
    }
    let cap: usize = s.bytes().map(|b| if plain(b) { 1 } else { 3 }).sum();
    // One exact-sized buffer instead of a one-char `String` (or a `format!`) per byte.
    let mut out = String::with_capacity(cap);
    for b in s.bytes() {
        if plain(b) {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0xf) as usize] as char);
        }
    }
    out
}

/// The project identifier a `#slug` or `#id` query names (finding unlisted projects, which search
/// omits). A bare `#` or ordinary text returns `None`.
pub fn parse_named(query: &str) -> Option<&str> {
    query
        .trim()
        .strip_prefix('#')
        .map(str::trim)
        .filter(|name| !name.is_empty())
}

fn base(url: &str) -> &str {
    url.trim_end_matches('/')
}

/// Builds a `GET /search` URL. `limit` is clamped to Modrinth's `1..=100` range.
pub fn search_url(
    api: &str,
    facets: &str,
    index: &str,
    offset: usize,
    limit: usize,
    query: &str,
) -> String {
    let mut url = format!(
        "{}/search?facets={}&index={}&offset={}&limit={}",
        base(api),
        encode(facets),
        encode(index),
        offset,
        limit.clamp(1, 100),
    );
    let query = query.trim();
    if !query.is_empty() {
        url.push_str("&query=");
        url.push_str(&encode(query));
    }
    url
}

/// Builds the facet JSON string for a resource-pack search: filters in one group are OR-ed and
/// distinct groups are AND-ed.
pub fn resourcepack_facets(selected: &[(&str, &str)]) -> String {
    let mut groups: Vec<(&str, Vec<String>)> = Vec::new();
    for &(group, value) in selected {
        let term = format!("{group}:{value}");
        match groups.iter_mut().find(|(g, _)| *g == group) {
            Some((_, terms)) => terms.push(term),
            None => groups.push((group, vec![term])),
        }
    }
    let mut all = Vec::with_capacity(groups.len() + 1);
    all.push(vec!["project_type:resourcepack".to_owned()]);
    for (_, terms) in groups {
        all.push(terms);
    }
    serde_json::to_string(&all).unwrap_or_else(|_| "[[\"project_type:resourcepack\"]]".to_owned())
}

/// Builds a `GET /project/{id_or_slug}` URL.
pub fn project_url(api: &str, id_or_slug: &str) -> String {
    format!("{}/project/{}", base(api), encode(id_or_slug))
}

/// Builds a `GET /projects?ids=[...]` URL.
pub fn projects_url(api: &str, ids: &[String]) -> Option<String> {
    let list = serde_json::to_string(ids).ok()?;
    Some(format!("{}/projects?ids={}", base(api), encode(&list)))
}

/// Builds a `GET /project/{id_or_slug}/members` URL.
pub fn members_url(api: &str, id_or_slug: &str) -> String {
    format!("{}/project/{}/members", base(api), encode(id_or_slug))
}

/// Builds a `GET /version/{id}` URL.
pub fn version_url(api: &str, id: &str) -> String {
    format!("{}/version/{}", base(api), encode(id))
}

/// Builds a `GET /project/{project}/version` URL.
pub fn versions_url(api: &str, project: &str) -> String {
    format!("{}/project/{}/version", base(api), encode(project))
}

/// Builds a `GET /project/{project}/version?game_versions=["..."]` URL.
pub fn versions_for_game_url(api: &str, project: &str, game_version: &str) -> String {
    let filter = serde_json::to_string(&[game_version]).unwrap_or_else(|_| "[]".to_owned());
    format!(
        "{}/project/{}/version?game_versions={}",
        base(api),
        encode(project),
        encode(&filter),
    )
}

/// Builds a `POST /version_files` URL.
pub fn version_files_url(api: &str) -> String {
    format!("{}/version_files", base(api))
}

/// Builds the JSON body for `POST /version_files`.
pub fn version_files_body<S: AsRef<str>>(hashes: &[S], algorithm: &str) -> Value {
    let hashes: Vec<&str> = hashes.iter().map(AsRef::as_ref).collect();
    json!({"hashes": hashes, "algorithm": algorithm})
}

/// Builds a `GET /tag/category` URL.
pub fn tag_category_url(api: &str) -> String {
    format!("{}/tag/category", base(api))
}

/// Builds a `GET /tag/loader` URL.
pub fn tag_loader_url(api: &str) -> String {
    format!("{}/tag/loader", base(api))
}

/// Builds a `GET /tag/game_version` URL.
pub fn tag_game_version_url(api: &str) -> String {
    format!("{}/tag/game_version", base(api))
}

/// Builds a project's web page URL (`{site}/{project_type}/{slug}`).
pub fn project_page_url(site: &str, project_type: &str, slug: &str) -> String {
    format!("{}/{project_type}/{slug}", base(site))
}

/// Extracts string entries from a JSON array with exact capacity allocation.
pub fn strings(v: &Value) -> Vec<String> {
    let arr = v.as_array();
    // Sized to the source array: `collect` from a filter_map grows by doubling and
    // retains the overshoot for the result's whole life in a browse list.
    let mut out = Vec::with_capacity(arr.map_or(0, Vec::len));
    for s in arr.into_iter().flatten() {
        if let Some(s) = s.as_str() {
            out.push(s.to_owned());
        }
    }
    out
}

fn text(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_owned()
}

/// Parsed raw hit from `GET /search`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectHit {
    pub id: String,
    pub slug: String,
    pub project_type: Option<String>,
    pub title: Option<String>,
    pub description: String,
    pub author: String,
    pub downloads: u64,
    pub icon_url: Option<String>,
    pub license: String,
}

/// Parsed raw project from `GET /project/{id_or_slug}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectRecord {
    pub id: String,
    pub slug: String,
    pub project_type: Option<String>,
    pub title: Option<String>,
    pub description: String,
    pub downloads: u64,
    pub icon_url: Option<String>,
    pub license_id: String,
}

/// One file attached to a version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileInfo {
    pub url: String,
    pub filename: String,
    pub size: u64,
    pub sha512: Option<String>,
    pub sha1: Option<String>,
    pub primary: bool,
}

/// One dependency entry attached to a version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DependencyInfo {
    pub dependency_type: String,
    pub project_id: Option<String>,
    pub version_id: Option<String>,
    /// True when `version_id` is present, non-null, and not a string.
    pub version_id_invalid: bool,
    pub file_name: Option<String>,
}

/// Parsed version from `GET /version/{id}` or `GET /project/{id}/version`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VersionInfo {
    pub id: String,
    pub number: String,
    pub published: String,
    pub status: Option<String>,
    pub game_versions: Vec<String>,
    pub loaders: Vec<String>,
    pub files: Vec<FileInfo>,
    pub dependencies: Vec<DependencyInfo>,
}

/// Extracts the raw `hits` slice and optional `total_hits` from a `GET /search` response.
pub fn parse_search_hits(value: &Value) -> Result<(&[Value], Option<u64>), String> {
    let hits = value
        .get("hits")
        .and_then(Value::as_array)
        .ok_or_else(|| "the reply has no hits".to_owned())?;
    Ok((hits, value.get("total_hits").and_then(Value::as_u64)))
}

/// Parses one hit from `GET /search`. Returns `None` only when `project_id` is missing.
pub fn parse_search_hit(hit: &Value) -> Option<ProjectHit> {
    Some(ProjectHit {
        id: hit.get("project_id")?.as_str()?.to_owned(),
        slug: text(&hit["slug"]),
        project_type: hit
            .get("project_type")
            .and_then(Value::as_str)
            .map(str::to_owned),
        title: hit.get("title").and_then(Value::as_str).map(str::to_owned),
        description: text(&hit["description"]),
        author: text(&hit["author"]),
        downloads: hit.get("downloads").and_then(Value::as_u64).unwrap_or(0),
        icon_url: hit
            .get("icon_url")
            .and_then(Value::as_str)
            .filter(|u| !u.is_empty())
            .map(str::to_owned),
        license: text(&hit["license"]),
    })
}

/// Parses one project from `GET /project/{id_or_slug}`. Returns `None` only when `id` is missing.
pub fn parse_project(project: &Value) -> Option<ProjectRecord> {
    Some(ProjectRecord {
        id: project.get("id")?.as_str()?.to_owned(),
        slug: text(&project["slug"]),
        project_type: project
            .get("project_type")
            .and_then(Value::as_str)
            .map(str::to_owned),
        title: project
            .get("title")
            .and_then(Value::as_str)
            .map(str::to_owned),
        description: text(&project["description"]),
        downloads: project
            .get("downloads")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        icon_url: project
            .get("icon_url")
            .and_then(Value::as_str)
            .filter(|u| !u.is_empty())
            .map(str::to_owned),
        license_id: text(&project["license"]["id"]),
    })
}

/// Parses one file entry from a version's `files` array.
pub fn parse_file_info(f: &Value) -> Option<FileInfo> {
    Some(FileInfo {
        url: f.get("url")?.as_str()?.to_owned(),
        filename: f.get("filename")?.as_str()?.to_owned(),
        size: f.get("size").and_then(Value::as_u64).unwrap_or(0),
        sha512: f
            .get("hashes")
            .and_then(|h| h.get("sha512"))
            .and_then(Value::as_str)
            .map(str::to_ascii_lowercase),
        sha1: f
            .get("hashes")
            .and_then(|h| h.get("sha1"))
            .and_then(Value::as_str)
            .map(str::to_ascii_lowercase),
        primary: f.get("primary").and_then(Value::as_bool).unwrap_or(false),
    })
}

/// Parses one version object from `GET /version/{id}` or `GET /project/{id}/version`.
pub fn parse_version(v: &Value) -> Option<VersionInfo> {
    let files_arr = v.get("files")?.as_array()?;
    let mut files = Vec::with_capacity(files_arr.len());
    files.extend(files_arr.iter().filter_map(parse_file_info));
    let deps_arr = v.get("dependencies").and_then(Value::as_array);
    let mut dependencies = Vec::with_capacity(deps_arr.map_or(0, Vec::len));
    for d in deps_arr.into_iter().flatten() {
        let version_id_val = d.get("version_id").unwrap_or(&Value::Null);
        let version_id = version_id_val.as_str().map(str::to_owned);
        let version_id_invalid = !version_id_val.is_null() && version_id.is_none();
        dependencies.push(DependencyInfo {
            dependency_type: text(&d["dependency_type"]),
            project_id: d
                .get("project_id")
                .and_then(Value::as_str)
                .map(str::to_owned),
            version_id,
            version_id_invalid,
            file_name: d
                .get("file_name")
                .and_then(Value::as_str)
                .map(str::to_owned),
        });
    }
    Some(VersionInfo {
        id: v.get("id")?.as_str()?.to_owned(),
        number: text(&v["version_number"]),
        published: text(&v["date_published"]),
        status: v.get("status").and_then(Value::as_str).map(str::to_owned),
        game_versions: strings(&v["game_versions"]),
        loaders: strings(&v["loaders"]),
        files,
        dependencies,
    })
}

/// Whether a version JSON object is listed (or omits `status`).
/// Unlisted and archived versions are excluded from install lists.
pub fn is_listed_version(v: &Value) -> bool {
    v.get("status")
        .and_then(Value::as_str)
        .is_none_or(|s| s == "listed")
}

/// Extracts the primary (or first) file from a version object without requiring an `id` field.
pub fn extract_version_file(version: &Value) -> Option<FileInfo> {
    let files = version.get("files")?.as_array()?;
    let file = files
        .iter()
        .find(|f| f.get("primary").and_then(Value::as_bool) == Some(true))
        .or_else(|| files.first())?;
    parse_file_info(file)
}

fn version_targets(version: &Value, target: &str) -> bool {
    version
        .get("game_versions")
        .and_then(Value::as_array)
        .is_some_and(|list| list.iter().any(|g| g.as_str() == Some(target)))
}

/// Selects the primary file of the newest listed version in `body`.
pub fn parse_version_file(body: &str) -> Result<FileInfo, String> {
    parse_version_file_preferring(body, &[])
}

/// Selects the primary file of the newest listed version, preferring any version that targets
/// one of `preferred_versions` in order before falling back to the newest listed version overall.
pub fn parse_version_file_preferring(
    body: &str,
    preferred_versions: &[&str],
) -> Result<FileInfo, String> {
    let value: Value = serde_json::from_str(body).map_err(|e| e.to_string())?;
    let versions = value
        .as_array()
        .ok_or_else(|| "the reply is not a version list".to_owned())?;
    let listed = || versions.iter().filter(|v| is_listed_version(v));
    for preferred in preferred_versions {
        if let Some(found) = listed()
            .filter(|v| version_targets(v, preferred))
            .find_map(extract_version_file)
        {
            return Ok(found);
        }
    }
    if let Some(found) = listed().find_map(extract_version_file) {
        return Ok(found);
    }
    Err("no version of this pack names this game version".into())
}

/// Resolves the primary pack file for `project`: requests `game_version` first, and if Modrinth
/// returns a version array with no usable listed file, fetches all versions and prefers
/// `preferred_fallbacks` in order.
pub fn resolve_version_file(
    api: &str,
    project: &str,
    game_version: &str,
    preferred_fallbacks: &[&str],
    mut fetch: impl FnMut(&str) -> Result<String, String>,
) -> Result<FileInfo, String> {
    let body = fetch(&versions_for_game_url(api, project, game_version))?;
    match parse_version_file(&body) {
        Ok(found) => Ok(found),
        Err(err) => {
            let is_array = serde_json::from_str::<Value>(&body)
                .ok()
                .is_some_and(|v| v.is_array());
            if is_array {
                let all_body = fetch(&versions_url(api, project))?;
                parse_version_file_preferring(&all_body, preferred_fallbacks)
            } else {
                Err(err)
            }
        }
    }
}

/// Parses `(id, title_or_slug)` pairs from a `GET /projects?ids=[...]` response.
pub fn parse_project_titles(projects: &Value) -> Vec<(String, String)> {
    projects
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| {
            let id = text(&p["id"]);
            let title = p["title"]
                .as_str()
                .filter(|s| !s.is_empty())
                .or_else(|| p["slug"].as_str().filter(|s| !s.is_empty()))?
                .to_owned();
            (!id.is_empty()).then_some((id, title))
        })
        .collect()
}

/// Parses `(id, icon_url)` pairs from a `GET /projects?ids=[...]` response.
pub fn parse_project_icons(projects: &Value) -> Vec<(String, String)> {
    projects
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| Some((text(&p["id"]), p.get("icon_url")?.as_str()?.to_owned())))
        .filter(|(id, url)| !id.is_empty() && !url.is_empty())
        .collect()
}

/// Parses usernames from a `GET /project/{id}/members` response, owners first then sorted by name.
pub fn parse_member_authors(members: &Value) -> Vec<String> {
    let mut owners: Vec<(bool, String)> = members
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let name = m["user"]["username"].as_str()?.to_owned();
            Some((m["role"].as_str() != Some("Owner"), name))
        })
        .collect();
    owners.sort();
    owners.into_iter().map(|(_, n)| n).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_API: &str = "https://modrinth.example/v2";
    const TEST_SITE: &str = "https://modrinth.example";

    #[test]
    fn encodes_reserved_and_keeps_unreserved_bytes() {
        assert_eq!(encode("abc-123_4.5~6"), "abc-123_4.5~6");
        assert_eq!(encode("a&b=c ../x"), "a%26b%3Dc%20..%2Fx");
        assert_eq!(encode("[\"26.4\"]"), "%5B%2226.4%22%5D");
    }

    #[test]
    fn parses_named_queries() {
        assert_eq!(parse_named("#pvc-plus"), Some("pvc-plus"));
        assert_eq!(parse_named("  #  oKsOeGEg  "), Some("oKsOeGEg"));
        assert_eq!(parse_named("#"), None);
        assert_eq!(parse_named(" # "), None);
        assert_eq!(parse_named("pvc-plus"), None);
        assert_eq!(parse_named(""), None);
    }

    #[test]
    fn builds_api_and_site_urls() {
        assert_eq!(
            search_url(
                "https://modrinth.example/v2/",
                r#"[["a"]]"#,
                "downloads",
                20,
                999,
                " blue "
            ),
            "https://modrinth.example/v2/search?facets=%5B%5B%22a%22%5D%5D&index=downloads&offset=20&limit=100&query=blue"
        );
        assert!(
            !search_url(TEST_API, "[]", "relevance", 0, 0, "  ").contains("&query="),
            "empty query omits query parameter"
        );
        assert!(search_url(TEST_API, "[]", "relevance", 0, 0, "").ends_with("&limit=1"));
        assert_eq!(
            project_url(TEST_API, "../search?a"),
            "https://modrinth.example/v2/project/..%2Fsearch%3Fa"
        );
        assert_eq!(
            members_url(TEST_API, "abc"),
            "https://modrinth.example/v2/project/abc/members"
        );
        assert_eq!(
            version_url(TEST_API, "v1"),
            "https://modrinth.example/v2/version/v1"
        );
        assert_eq!(
            versions_for_game_url(TEST_API, "abc", "26.4"),
            "https://modrinth.example/v2/project/abc/version?game_versions=%5B%2226.4%22%5D"
        );
        assert_eq!(
            projects_url(TEST_API, &["a".into(), "b".into()]).as_deref(),
            Some("https://modrinth.example/v2/projects?ids=%5B%22a%22%2C%22b%22%5D")
        );
        assert_eq!(
            version_files_url(TEST_API),
            "https://modrinth.example/v2/version_files"
        );
        assert_eq!(
            tag_category_url(TEST_API),
            "https://modrinth.example/v2/tag/category"
        );
        assert_eq!(
            tag_loader_url(TEST_API),
            "https://modrinth.example/v2/tag/loader"
        );
        assert_eq!(
            tag_game_version_url(TEST_API),
            "https://modrinth.example/v2/tag/game_version"
        );
        assert_eq!(
            project_page_url(TEST_SITE, "datapack", "terralith"),
            "https://modrinth.example/datapack/terralith"
        );
        assert_eq!(
            version_files_body(&["aa", "bb"], "sha512"),
            json!({"hashes": ["aa", "bb"], "algorithm": "sha512"})
        );
    }

    #[test]
    fn groups_resourcepack_facets_by_or_and_and() {
        assert_eq!(
            resourcepack_facets(&[]),
            r#"[["project_type:resourcepack"]]"#
        );
        assert_eq!(
            resourcepack_facets(&[("resolutions", "16x"), ("resolutions", "32x")]),
            r#"[["project_type:resourcepack"],["resolutions:16x","resolutions:32x"]]"#
        );
        assert_eq!(
            resourcepack_facets(&[("categories", "realistic"), ("resolutions", "16x")]),
            r#"[["project_type:resourcepack"],["categories:realistic"],["resolutions:16x"]]"#
        );
    }

    #[test]
    fn parses_hits_projects_versions_and_members() {
        let search = json!({
            "total_hits": 2,
            "hits": [
                {
                    "project_id": "aa",
                    "slug": "blue",
                    "project_type": "resourcepack",
                    "title": "Blue",
                    "description": "d",
                    "author": "alice",
                    "downloads": 12,
                    "icon_url": "https://img.example/blue.png",
                    "license": "MIT"
                },
                {"title": "missing id"}
            ]
        });
        let (hits, total) = parse_search_hits(&search).unwrap();
        assert_eq!((hits.len(), total), (2, Some(2)));
        let hit = parse_search_hit(&hits[0]).unwrap();
        assert_eq!(hit.id, "aa");
        assert_eq!(hit.title.as_deref(), Some("Blue"));
        assert_eq!(hit.author, "alice");
        assert_eq!(hit.license, "MIT");
        assert!(parse_search_hit(&hits[1]).is_none());
        assert!(parse_search_hits(&json!({})).is_err());

        let project = parse_project(&json!({
            "id": "p1",
            "slug": "pack",
            "project_type": "resourcepack",
            "title": "Pack",
            "description": "desc",
            "downloads": 5,
            "icon_url": "",
            "license": {"id": "CC0-1.0"}
        }))
        .unwrap();
        assert_eq!(project.id, "p1");
        assert_eq!(project.icon_url, None);
        assert_eq!(project.license_id, "CC0-1.0");

        let version = parse_version(&json!({
            "id": "v1",
            "version_number": "1.0",
            "date_published": "2026-01-01T00:00:00Z",
            "status": "listed",
            "game_versions": ["26.4"],
            "loaders": ["minecraft"],
            "files": [
                {
                    "url": "https://cdn.example/p.zip",
                    "filename": "p.zip",
                    "size": 42,
                    "primary": true,
                    "hashes": {"sha512": "AB12", "sha1": "CD34"}
                }
            ],
            "dependencies": [
                {"dependency_type": "required", "project_id": "dep", "version_id": 123}
            ]
        }))
        .unwrap();
        assert_eq!(version.files[0].sha512.as_deref(), Some("ab12"));
        assert_eq!(version.files[0].sha1.as_deref(), Some("cd34"));
        assert!(version.dependencies[0].version_id_invalid);

        assert_eq!(
            parse_member_authors(&json!([
                {"role": "Member", "user": {"username": "zoe"}},
                {"role": "Owner", "user": {"username": "bob"}},
                {"role": "Member", "user": {"username": "amy"}}
            ])),
            vec!["bob", "amy", "zoe"]
        );
        assert_eq!(
            parse_project_titles(&json!([
                {"id": "1", "title": "First", "slug": "first"},
                {"id": "2", "title": "", "slug": "second"},
                {"id": "", "title": "Ignored"}
            ])),
            vec![("1".into(), "First".into()), ("2".into(), "second".into())]
        );
        assert_eq!(
            parse_project_icons(&json!([
                {"id": "1", "icon_url": "https://img.example/1.png"},
                {"id": "2", "icon_url": ""},
                {"id": "3"}
            ])),
            vec![("1".into(), "https://img.example/1.png".into())]
        );
    }

    #[test]
    fn primary_file_wins_and_falls_back_to_first_when_unmarked() {
        let body = json!([
            {
                "files": [
                    {"url": "https://cdn.example/x.txt", "filename": "x.txt", "primary": false},
                    {
                        "url": "https://cdn.example/p.zip",
                        "filename": "p.zip",
                        "primary": true,
                        "hashes": {"sha1": "ABC"}
                    }
                ]
            },
            {
                "files": [
                    {"url": "https://cdn.example/old.zip", "filename": "old.zip", "primary": true}
                ]
            }
        ])
        .to_string();
        let file = parse_version_file(&body).unwrap();
        assert_eq!(
            (file.url.as_str(), file.filename.as_str()),
            ("https://cdn.example/p.zip", "p.zip")
        );
        assert_eq!(file.sha1.as_deref(), Some("abc"));

        let unmarked = json!([
            {"files": [{"url": "https://cdn.example/a.zip", "filename": "a.zip"}]}
        ])
        .to_string();
        assert_eq!(parse_version_file(&unmarked).unwrap().filename, "a.zip");
        assert!(parse_version_file("[]").is_err());
    }

    #[test]
    fn filters_unlisted_and_archived_versions_and_resolves_fallback() {
        let ver = |name: &str, status: &str, game: &str| {
            json!({
                "status": status,
                "game_versions": [game],
                "files": [{"url": format!("https://cdn.example/{name}"), "filename": name}]
            })
        };
        let body = json!([
            ver("arch.zip", "archived", "26.4"),
            ver("unlisted.zip", "unlisted", "26.4"),
            ver("ok.zip", "listed", "26.3")
        ])
        .to_string();
        for preferred in [&[][..], &["26.4"][..], &["26.3"][..]] {
            assert_eq!(
                parse_version_file_preferring(&body, preferred)
                    .unwrap()
                    .filename,
                "ok.zip",
                "{preferred:?}"
            );
        }
        assert!(
            parse_version_file(&json!([ver("arch.zip", "archived", "26.4")]).to_string()).is_err()
        );

        let mut exact_calls = Vec::new();
        let exact = resolve_version_file(TEST_API, "abc", "26.4", &["26.3"], |url| {
            exact_calls.push(url.to_owned());
            Ok(json!([ver("exact.zip", "listed", "26.4")]).to_string())
        })
        .unwrap();
        assert_eq!(exact.filename, "exact.zip");
        assert_eq!(
            exact_calls,
            vec![versions_for_game_url(TEST_API, "abc", "26.4")]
        );

        let mut err_calls = 0;
        let err = resolve_version_file(TEST_API, "abc", "26.4", &["26.3"], |_| {
            err_calls += 1;
            Err("HTTP 503".into())
        })
        .unwrap_err();
        assert_eq!(err, "HTTP 503");
        assert_eq!(err_calls, 1);

        let mut calls = Vec::new();
        let picked = resolve_version_file(TEST_API, "abc", "26.4", &["26.3"], |url| {
            calls.push(url.to_owned());
            if url.contains("game_versions=") {
                Ok("[]".into())
            } else {
                Ok(json!([
                    ver("future.zip", "listed", "26.5"),
                    ver("old.zip", "listed", "1.21.1"),
                    ver("compat.zip", "listed", "26.3")
                ])
                .to_string())
            }
        })
        .unwrap();
        assert_eq!(picked.filename, "compat.zip");
        assert_eq!(
            calls,
            vec![
                versions_for_game_url(TEST_API, "abc", "26.4"),
                versions_url(TEST_API, "abc"),
            ]
        );
    }
}
