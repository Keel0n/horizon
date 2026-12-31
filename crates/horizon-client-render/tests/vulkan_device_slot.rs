use horizon_client_render::render_slots::vulkan_device::{self, VulkanDeviceRequest};
use std::sync::atomic::{AtomicUsize, Ordering};

static CALLS: AtomicUsize = AtomicUsize::new(0);

fn dummy_picker(_instance: u64) -> Option<u64> {
    Some(0x1234)
}

fn on_vulkan_request(req: &mut VulkanDeviceRequest) {
    CALLS.fetch_add(1, Ordering::SeqCst);
    req.request_instance_extension("VK_KHR_external_memory_capabilities");
    req.request_instance_extension("VK_KHR_external_memory_capabilities");
    req.request_device_extension("VK_KHR_external_memory");
    req.request_device_extension("VK_KHR_external_semaphore");
    req.set_adapter_picker(dummy_picker);
}

#[test]
fn vulkan_device_request_dispatches_once_and_caches() {
    assert!(!vulkan_device::is_installed());
    vulkan_device::install(|| Some(on_vulkan_request));
    assert!(vulkan_device::is_installed());

    let first = vulkan_device::collect_once();
    let second = vulkan_device::collect_once();
    assert_eq!(CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(
        first.instance_extensions(),
        &["VK_KHR_external_memory_capabilities".to_owned()]
    );
    assert_eq!(
        first.device_extensions(),
        &[
            "VK_KHR_external_memory".to_owned(),
            "VK_KHR_external_semaphore".to_owned(),
        ]
    );
    assert!(first.adapter_picker().is_some());
    assert_eq!(second.device_extensions(), first.device_extensions());
}

/// A mod's `VK_KHR_buffer_device_address` opens a device that has it, without ray queries, and
/// whose memory works.
#[cfg(not(target_vendor = "apple"))]
#[test]
fn a_requested_buffer_device_address_is_granted_without_ray_queries() {
    const NAME: &str = "VK_KHR_buffer_device_address";
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skipped: no Vulkan adapter");
        return;
    };
    let desc = wgpu::DeviceDescriptor::default();
    let Some(Ok((device, queue))) = horizon_hdr::vulkan_interop::open_vulkan_device_with_extensions(
        &adapter,
        &desc,
        &[NAME.to_owned()],
    ) else {
        eprintln!("skipped: {NAME} not offered");
        return;
    };
    let granted = vulkan_device::device_handles(&device)
        .unwrap()
        .enabled_device_extensions;
    assert_eq!(
        granted.iter().filter(|e| *e == NAME).count(),
        1,
        "{granted:?}"
    );
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 1 << 20,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, &[1; 64]);
    let sent = queue.submit([]);
    let wait = wgpu::PollType::Wait {
        submission_index: sent,
        timeout: None,
    };
    assert!(device.poll(wait).is_ok());
}
