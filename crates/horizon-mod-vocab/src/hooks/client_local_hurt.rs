//! The `client_local_hurt` hook: declarations the mod API generator reads (see `hooks/mod.rs`).

pub trait Hooks {
    /// The local player's health dropped by `damage` through a `SetHealth` packet and its hurt
    /// flash would start (`LocalPlayer.hurtTo`). `hurt_time` starts at 10 ticks and is how
    /// long the red model overlay and the camera tilt last; at 0 or less there is neither.
    /// The damage cooldown and remembered damage follow the drop either way. Does not fire
    /// for healing, nor for the server's notice of a blow, which `client_living_hurt` hears
    /// and which starts the same flash by itself. Client-side.
    #[hook(
        side = "client",
        contract = "listen",
        cancellable = false,
        neoforge = "none (vanilla LocalPlayer.hurtTo)",
        target = "horizon_client::game::native_hooks::client_living_hurt::Game<'_>::native_client_local_hurt"
    )]
    fn client_local_hurt(damage: f32, hurt_time: &mut i32);
}
