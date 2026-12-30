use super::*;

pub(super) fn settings_json(s: &backend::Settings) -> serde_json::Value {
    serde_json::json!({
        "selected_version": instances::selected().resolve_version(None).ok(),
        "game_architecture": s.game_architecture.name(),
        "minecraft_dir": s.minecraft_dir,
        "server_dir": backend::server_dir(None),
        "install_new_versions": s.install_new_versions.unwrap_or(true),
        "prune_old_versions": s.auto_prune(),
        "keep_versions": s.keep_newest(),
        "game_args": s.game_args,
        "proxy": s.proxy.as_deref().map(without_password),
        "custom_cert_path": s.custom_cert_path,
        "desktop_entry": s.desktop_entry.unwrap_or(true),
        "cli_path": s.cli_path.unwrap_or(true),
        "while_playing": s.while_playing.name(),
        "language": s.language.map_or("system", |l| l.code()),
        "accent": s.accent.name(),
        "background": horizon_launcher::themes::background(&backend::data_dir(), s.background.as_deref()),
        "cache_limit_gib": s.cache_limit_gib.unwrap_or(horizon_launcher::storage::policy::DEFAULT_LIMIT_GIB),
        "no_ai": backend::no_ai(),
    })
}

/// A proxy address as it may be printed: the user and password before its `@` hidden.
fn without_password(proxy: &str) -> String {
    let Some((login, host)) = proxy.rsplit_once('@') else {
        return proxy.to_owned();
    };
    let scheme = login.find("://").map_or("", |at| &login[..at + 3]);
    format!("{scheme}***@{host}")
}

#[cfg(test)]
mod proxy_tests {
    #[test]
    fn a_proxy_password_is_not_printed() {
        let shown = super::without_password("http://alex:p@ss@proxy.example:3128");
        assert_eq!(shown, "http://***@proxy.example:3128");
        let plain = "socks5://proxy.example:1080";
        assert_eq!(super::without_password(plain), plain);
    }
}
