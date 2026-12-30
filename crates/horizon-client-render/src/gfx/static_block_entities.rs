//! Static block entities on the GPU: the frame's upload of their sections.

use super::*;

impl Renderer {
    /// Uploads the sections of static block entities that changed, and the camera's transform for
    /// them. The quads in view, or `None` without the room for the indices they need (#13624).
    pub(super) fn upload_static_block_entities(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame,
    ) -> Option<u32> {
        let static_sections = frame.static_block_entities;
        let mut static_bytes_uploaded = 0;
        let catalog_revision = frame.static_block_entity_stats.snapshot_revision;
        if catalog_revision != self.static_entity_catalog_revision {
            let mut evicted = Vec::new();
            self.static_entity_sections.retain(|section, _| {
                let keep = static_sections
                    .binary_search_by_key(section, |snapshot| snapshot.section)
                    .is_ok();
                if !keep {
                    evicted.push(*section);
                }
                true
            });
            for section in evicted {
                if let Some(gpu) = self.static_entity_sections.remove(&section) {
                    self.static_entity_pool.put_vertex(gpu.capacity, gpu.buffer);
                    self.static_entity_pool.put_origin(gpu.origin_buffer);
                }
            }
            // A section without the room for its buffers (#13624) keeps what it had and is
            // uploaded again on a later frame: the catalog's revision waits for it.
            let mut missed = false;
            // Unmapped and written through the queue: a buffer mapped at creation that found no
            // room panics instead of reporting it.
            let origin = |pool: &mut StaticEntityBufferPool,
                          device: &wgpu::Device,
                          queue: &submit::Queue,
                          origin: &[i32; 3]| {
                let buffer = pool.take_origin().or_else(|| {
                    frame_targets::made(device, frame_targets::Kind::Buffers, || {
                        device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("Static block-entity section origin"),
                            size: std::mem::size_of_val(origin) as u64,
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        })
                    })
                })?;
                queue.write_buffer(&buffer, 0, bytemuck::bytes_of(origin));
                Some(buffer)
            };
            let vertex_buffer =
                |pool: &mut StaticEntityBufferPool, device: &wgpu::Device, needed: u64| {
                    if let Some(reused) = pool.take_vertex(needed) {
                        return Some(reused);
                    }
                    let capacity = needed.next_power_of_two().max(4);
                    let buffer = frame_targets::buffer(
                        device,
                        "Static block-entity section vertices",
                        capacity * std::mem::size_of::<Vertex>() as u64,
                        wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    )?;
                    Some((capacity, buffer))
                };
            for snapshot in static_sections {
                let vertices = snapshot.vertices.len() as u64;
                if !self.static_entity_sections.contains_key(&snapshot.section) {
                    let Some(origin_buffer) = origin(
                        &mut self.static_entity_pool,
                        &self.device,
                        &self.queue,
                        &snapshot.origin,
                    ) else {
                        missed = true;
                        continue;
                    };
                    let Some((capacity, buffer)) =
                        vertex_buffer(&mut self.static_entity_pool, &self.device, vertices)
                    else {
                        self.static_entity_pool.put_origin(origin_buffer);
                        missed = true;
                        continue;
                    };
                    static_bytes_uploaded += std::mem::size_of_val(&snapshot.origin) as u64;
                    self.static_entity_sections.insert(
                        snapshot.section,
                        GpuStaticEntitySection {
                            buffer,
                            origin_buffer,
                            origin: Some(snapshot.origin),
                            capacity,
                            revision: 0,
                            vertices: 0,
                            blended: false,
                        },
                    );
                }
                let gpu = self
                    .static_entity_sections
                    .get_mut(&snapshot.section)
                    .expect("made above");
                if gpu.origin != Some(snapshot.origin) {
                    self.queue.write_buffer(
                        &gpu.origin_buffer,
                        0,
                        bytemuck::bytes_of(&snapshot.origin),
                    );
                    gpu.origin = Some(snapshot.origin);
                    static_bytes_uploaded += std::mem::size_of_val(&snapshot.origin) as u64;
                }
                if gpu.revision == snapshot.revision {
                    continue;
                }
                if vertices > gpu.capacity {
                    let Some((capacity, buffer)) =
                        vertex_buffer(&mut self.static_entity_pool, &self.device, vertices)
                    else {
                        missed = true;
                        continue;
                    };
                    let old_capacity = std::mem::replace(&mut gpu.capacity, capacity);
                    let old_buffer = std::mem::replace(&mut gpu.buffer, buffer);
                    self.static_entity_pool.put_vertex(old_capacity, old_buffer);
                }
                self.uploads.buffer(
                    encoder,
                    &gpu.buffer,
                    0,
                    bytemuck::cast_slice(&snapshot.vertices),
                );
                static_bytes_uploaded += vertices * std::mem::size_of::<Vertex>() as u64;
                gpu.revision = snapshot.revision;
                gpu.vertices = vertices as u32;
                gpu.blended = snapshot.blended;
            }
            if missed {
                self.static_entity_pool.clear();
            } else {
                self.static_entity_catalog_revision = catalog_revision;
            }
        }
        let static_entity_quads = frame
            .visible_static_block_entity_sections
            .iter()
            .filter_map(|section| self.static_entity_sections.get(section))
            .map(|section| section.vertices / 4)
            .sum::<u32>();
        let max_static_section_quads = frame
            .visible_static_block_entity_sections
            .iter()
            .filter_map(|section| self.static_entity_sections.get(section))
            .map(|section| section.vertices / 4)
            .max()
            .unwrap_or(0);
        if max_static_section_quads > self.static_entity_index_quads {
            let quads = max_static_section_quads.next_power_of_two();
            let indices = Self::grown_quad_indices(&self.device, &self.queue, quads)?;
            self.static_entity_index_quads = quads;
            self.static_entity_indices = indices;
        }
        // A Horizon pack's shadow pass draws every retained section, not only those in view.
        // Those are extra casters: when the indices can't grow for them, the frame goes on and
        // the shadow pass leaves out the sections that don't fit.
        if self.native_entity_shadow() {
            let max_resident_quads = (self.static_entity_sections.values())
                .map(|section| section.vertices / 4)
                .max()
                .unwrap_or(0);
            if max_resident_quads > self.static_entity_index_quads {
                let quads = max_resident_quads.next_power_of_two();
                if let Some(indices) = Self::grown_quad_indices(&self.device, &self.queue, quads) {
                    self.static_entity_index_quads = quads;
                    self.static_entity_indices = indices;
                }
            }
        }
        // A Horizon pack's shadow pass places every resident section, in view or not.
        let placed = !frame.visible_static_block_entity_sections.is_empty()
            || frame.still_skulls.is_some_and(|s| !s.sections.is_empty())
            || (self.native_entity_shadow() && !self.static_entity_sections.is_empty());
        if placed && self.static_entity_camera != Some(frame.camera) {
            let camera_floor = [
                frame.camera.x.floor() as i32,
                frame.camera.y.floor() as i32,
                frame.camera.z.floor() as i32,
            ];
            let transform = StaticEntityUniform {
                camera_block: [camera_floor[0], camera_floor[1], camera_floor[2], 0],
                camera_fraction: [
                    (frame.camera.x - f64::from(camera_floor[0])) as f32,
                    (frame.camera.y - f64::from(camera_floor[1])) as f32,
                    (frame.camera.z - f64::from(camera_floor[2])) as f32,
                    0.0,
                ],
            };
            self.uploads.buffer(
                encoder,
                &self.static_entity_transform,
                0,
                bytemuck::bytes_of(&transform),
            );
            static_bytes_uploaded += std::mem::size_of::<StaticEntityUniform>() as u64;
            self.static_entity_camera = Some(frame.camera);
        }
        self.static_entity_frame_stats = frame.static_block_entity_stats;
        self.static_entity_frame_stats.static_bytes_uploaded = static_bytes_uploaded;
        Some(static_entity_quads)
    }

    /// Uploads the still skulls' changed sections. False without the room for them.
    pub(super) fn upload_still_skulls(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame: Option<&StillSkullFrame>,
    ) -> bool {
        let Some(frame) = frame else {
            self.skull_draws = None;
            return true;
        };
        if self.skull_draws.is_none() && !frame.sections.is_empty() {
            let camera = self.static_entity_pipeline.get_bind_group_layout(1);
            self.skull_draws =
                frame_targets::made(&self.device, frame_targets::Kind::Buffers, || {
                    still_skulls::SkullDraws::new(
                        &self.device,
                        &self.reuse,
                        &self.entity_bindings,
                        &camera,
                        self.output.frame.format,
                        self.output.frame.linear_light,
                    )
                });
            if self.skull_draws.is_none() {
                return false;
            }
        }
        let Some(draws) = &mut self.skull_draws else {
            return true;
        };
        let uploaded = draws.upload(&self.device, &self.queue, &mut self.uploads, encoder, frame);
        draws.trim();
        uploaded
    }
}
