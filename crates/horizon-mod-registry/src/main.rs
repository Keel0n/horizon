//! `horizon-mod-registry`: serves on `HOST`:`PORT` (default 0.0.0.0:8080). Configured by the
//! environment (see `Config::from_env`); keeps the ratings in `REGISTRY_DB`.
use std::net::SocketAddr;

use horizon_mod_registry::{App, Config, listen_address, router};

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() {
    // `HOST`: the address to listen on (127.0.0.1 on the host, where only the Cloudflare Tunnel reaches it).
    // Read lossily, so a value that isn't Unicode is refused as one that doesn't parse, not taken as unset.
    let address =
        listen_address(|name| std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()))
            .unwrap_or_else(|e| panic!("horizon-mod-registry: {e}"));
    let config = Config::from_env().unwrap_or_else(|e| panic!("horizon-mod-registry: {e}"));
    let repo = format!("{} as {}", config.github.repo, config.github.bot());
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .unwrap_or_else(|e| panic!("{address}: {e}"));
    // The address bound, not the one asked for: `PORT=0` gets a free port.
    let bound = listener.local_addr().unwrap_or(address);
    eprintln!("horizon-mod-registry: listening on {bound}, submitting to {repo}");
    let app = App::new(config).unwrap_or_else(|e| panic!("horizon-mod-registry: {e}"));
    axum::serve(
        listener,
        router(app).into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(stop_requested())
    .await
    .unwrap_or_else(|e| panic!("{e}"));
}

/// Done at the first request to stop: Ctrl-C, SIGTERM (a service stop, `docker stop`, a deploy
/// restarting the unit) or SIGHUP (the terminal closing). The requests in flight then finish before
/// the process ends. The handlers are in place when this returns, not at the future's first poll.
#[cfg(unix)]
fn stop_requested() -> impl Future<Output = ()> {
    use tokio::signal::unix::{SignalKind, signal};
    let on =
        |kind| signal(kind).unwrap_or_else(|e| panic!("horizon-mod-registry: signal handler: {e}"));
    let mut interrupt = on(SignalKind::interrupt());
    let mut terminate = on(SignalKind::terminate());
    let mut hangup = on(SignalKind::hangup());
    async move {
        tokio::select! {
            _ = interrupt.recv() => {}
            _ = terminate.recv() => {}
            _ = hangup.recv() => {}
        }
        // A request that never finishes must not hold the stop. Under `docker stop`'s 10 s.
        tokio::spawn(async {
            tokio::time::sleep(std::time::Duration::from_secs(8)).await;
            std::process::exit(0);
        });
    }
}

/// Done at Ctrl-C: the only stop request there is to wait for off Unix.
#[cfg(not(unix))]
async fn stop_requested() {
    let _ = tokio::signal::ctrl_c().await;
}
