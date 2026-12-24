mod crate_root {
    // Dispatch fixtures isolate ordering; the game's tests cover the size limit.
    mod text {
        pub(crate) mod death_message {
            pub(crate) fn limit_death_message<T>(_: &str, _: &T, _: &mut T) {}
        }
    }
}
