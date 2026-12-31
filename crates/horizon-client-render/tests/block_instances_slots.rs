use horizon_client_render::gfx::BlockInstances;
use horizon_client_render::render_slots::{self, Slots};

/// Falling blocks stay vertices in the entity stream on a device that can't bind their models
/// (Vulkan promises only 16 KiB), and for a mod that only listens to `world_drawn`, which is
/// handed that stream.
#[test]
fn blocks_are_instances_only_where_they_fit_and_no_mod_reads_the_stream() {
    let limits = wgpu::Limits::default();
    let small = wgpu::Limits {
        max_uniform_buffer_binding_size: 16 << 10,
        ..limits.clone()
    };
    assert!(BlockInstances::usable(&limits));
    assert!(!BlockInstances::usable(&small));
    render_slots::install(Slots {
        world_views: |_| {},
        world_views_hooked: || false,
        world_view_drawn: |_| {},
        world_drawn: |_| {},
        hand_drawn: |_| {},
        render_needs: |_| {},
        world_drawn_hooked: || true,
        hand_drawn_hooked: || false,
        world_clouds: |_| {},
        world_clouds_hooked: || false,
    });
    assert!(!BlockInstances::usable(&limits));
}
