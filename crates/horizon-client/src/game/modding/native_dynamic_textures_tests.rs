//! A client mod's standalone GPU dynamic textures and world-draw render-type binding (#19396).
use crate::game::{host::draw::GameDrawContext, native_block_entity_draw::BlockEntityDraw};
use glam::Mat4;
use horizon_client::{
    block_entity_render::diffuse_lights,
    gfx::{
        DYNAMIC_OPAQUE_OVERLAY, DYNAMIC_TRANSLUCENT_OVERLAY, dynamic_texture_handle,
        entity_pixel_test::render_hud,
    },
    hud::{
        HudBatch,
        dynamic_textures::{DynamicRenderTypeKind, DynamicRenderTypes, DynamicTextures},
    },
    mesher::culls_back,
};
use mod_api::{
    DrawContext, DynamicTextureError, GuiEntityLook, GuiEntityView, GuiPlayerSkinError, Hooks,
    Identifier, ModEntry, PlayerModel, RenderAssets,
    content::crash::{ModCall, ModGuard},
};
use mod_platform::testing::with_mods;

const SIZE: [u32; 2] = [64, 64];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];

/// A mod with no hook and no mixin: it only uses the API.
struct ApiOnly;

#[mod_api::__subscriptions]
impl Hooks for ApiOnly {}

fn in_mod(id: &'static str) -> ModGuard {
    mod_platform::content::crash::enter_native_mod(ModCall {
        id,
        hook: "client_tick_post",
        part: None,
    })
}

#[test]
fn render_type_handles_are_memoized_per_kind_and_texture_id() {
    let mut table = DynamicRenderTypes::default();
    let tex_a = Identifier::parse("api-only:screen/a").unwrap();
    let tex_b = Identifier::parse("api-only:screen/b").unwrap();

    let solid_a1 = table.intern(DynamicRenderTypeKind::EntitySolid, &tex_a);
    let solid_a2 = table.intern(DynamicRenderTypeKind::EntitySolid, &tex_a);
    let cutout_a = table.intern(DynamicRenderTypeKind::EntityCutout, &tex_a);
    let trans_a = table.intern(DynamicRenderTypeKind::EntityTranslucent, &tex_a);
    let solid_b = table.intern(DynamicRenderTypeKind::EntitySolid, &tex_b);

    assert_eq!(solid_a1, solid_a2);
    assert_ne!(solid_a1, cutout_a);
    assert_ne!(solid_a1, trans_a);
    assert_ne!(cutout_a, trans_a);
    assert_ne!(solid_a1, solid_b);

    assert_eq!(
        table.get(solid_a1),
        Some((DynamicRenderTypeKind::EntitySolid, "api-only:screen/a"))
    );
    assert_eq!(
        table.get(trans_a),
        Some((
            DynamicRenderTypeKind::EntityTranslucent,
            "api-only:screen/a"
        ))
    );
}

#[test]
fn textured_quad_validates_live_texture_hand_draw_and_encodes_handle() {
    let atlas = horizon_client::hud::HudAtlas::boot();
    let mut textures = DynamicTextures::default();
    let mut render_types = DynamicRenderTypes::default();
    let tex_id = Identifier::parse("api-only:monitor/feed").unwrap();
    let solid_rt = render_types.intern(DynamicRenderTypeKind::EntitySolid, &tex_id);
    let trans_rt = render_types.intern(DynamicRenderTypeKind::EntityTranslucent, &tex_id);

    let corners = [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let uv = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];

    let submit = |draw: &mut BlockEntityDraw,
                  rt: mod_api::RenderTypeRef,
                  c: [[f32; 3]; 4],
                  u: [[f32; 2]; 4],
                  textures: &DynamicTextures| {
        let Some((kind, name)) = render_types.get(rt) else {
            return false;
        };
        let Some((handle, _)) = textures.lookup(name) else {
            return false;
        };
        draw.test_dynamic_textured_quad(kind, handle, c, u, 0xFF_FFFF)
    };

    let mut draw = BlockEntityDraw::posed(
        0.0,
        0,
        0x00F0_00F0,
        [0; 3],
        Mat4::IDENTITY,
        diffuse_lights(false),
        Vec::new(),
    );
    // Texture not yet created -> refused, no vertices.
    assert!(!submit(&mut draw, solid_rt, corners, uv, &textures));
    assert!(draw.vertices_len() == 0);

    // Create the dynamic texture.
    textures
        .create(
            &atlas,
            Some("api-only"),
            &tex_id,
            [16, 16],
            &GREEN.repeat(16 * 16),
        )
        .unwrap();
    let (handle, _) = textures.lookup("api-only:monitor/feed").unwrap();

    // Non-finite corner or UV -> refused.
    let mut bad_corners = corners;
    bad_corners[0][0] = f32::NAN;
    assert!(!submit(&mut draw, solid_rt, bad_corners, uv, &textures));
    let mut bad_uv = uv;
    bad_uv[1][1] = f32::INFINITY;
    assert!(!submit(&mut draw, solid_rt, corners, bad_uv, &textures));
    assert_eq!(draw.vertices_len(), 0);

    // First-person hand draw -> refused.
    let mut hand_draw = BlockEntityDraw::posed(
        0.0,
        0,
        0x00F0_00F0,
        [0; 3],
        Mat4::IDENTITY,
        diffuse_lights(false),
        Vec::new(),
    )
    .for_hand();
    assert!(!submit(&mut hand_draw, solid_rt, corners, uv, &textures));
    assert_eq!(hand_draw.vertices_len(), 0);

    // Valid solid and translucent quads emit 4 vertices each with unit UVs and encoded handle.
    assert!(submit(&mut draw, solid_rt, corners, uv, &textures));
    assert!(submit(&mut draw, trans_rt, corners, uv, &textures));
    let verts = draw.into_vertices();
    assert_eq!(verts.len(), 8);
    assert_eq!(verts[0].layer, DYNAMIC_OPAQUE_OVERLAY);
    assert_eq!(dynamic_texture_handle(&verts[0]), handle);
    assert_eq!(verts[0].uv, [0.0, 0.0]);
    assert_eq!(verts[2].uv, [1.0, 1.0]);
    assert!(culls_back(verts[0].normal));

    assert_eq!(verts[4].layer, DYNAMIC_TRANSLUCENT_OVERLAY);
    assert_eq!(dynamic_texture_handle(&verts[4]), handle);
    assert!(!culls_back(verts[4].normal));

    // Unlit textured_quad emits FULL_BRIGHT light and full-brightness tint even at light 0.
    let mut unlit_draw = BlockEntityDraw::posed(
        0.0,
        0,
        0,
        [0; 3],
        Mat4::IDENTITY,
        diffuse_lights(false),
        Vec::new(),
    );
    unlit_draw.test_set_unlit(true);
    assert!(submit(&mut unlit_draw, trans_rt, corners, uv, &textures));
    assert!(submit(&mut unlit_draw, solid_rt, corners, uv, &textures));
    let unlit_verts = unlit_draw.into_vertices();
    assert_eq!(unlit_verts.len(), 8);
    for v in &unlit_verts {
        assert_eq!(v.light, horizon_client::mobs::render::FULL_BRIGHT);
        assert_eq!(v.color, 0xFFFF_FFFF);
    }
    assert!(!culls_back(unlit_verts[0].normal));
    assert!(culls_back(unlit_verts[4].normal));

    // Releasing the texture makes future submissions return false.
    textures.free(Some("api-only"), &tex_id).unwrap();
    let mut after = BlockEntityDraw::posed(
        0.0,
        0,
        0x00F0_00F0,
        [0; 3],
        Mat4::IDENTITY,
        diffuse_lights(false),
        Vec::new(),
    );
    assert!(!submit(&mut after, solid_rt, corners, uv, &textures));
}

#[test]
#[ignore = "daily"]
fn title_previews_an_owned_skin_with_both_models_and_outer_layers() {
    let mods = vec![ModEntry::new("api-only", Box::new(ApiOnly))];
    with_mods(mods.into(), || {
        crate::game::native_entity_refs::tests::with_client_game(|game| {
            let saves = tempfile::tempdir().unwrap();
            game.show_title(game.new_title(saves.path().to_path_buf()));
            assert!(game.player.is_none() && game.player_model.is_none());
            let skin = Identifier::parse("api-only:preview/skin").unwrap();
            let wrong_size = Identifier::parse("api-only:preview/wrong-size").unwrap();
            let view = GuiEntityView::new(
                [9.0, 7.0, 55.0, 57.0],
                24.0,
                0.0,
                GuiEntityLook::At([32.0, 32.0]),
            );
            let mut refused = HudBatch::scratch(SIZE);
            assert_eq!(
                GameDrawContext::new(game, &mut refused).player_skin(
                    &skin,
                    PlayerModel::Slim,
                    view
                ),
                Err(GuiPlayerSkinError::BadTexture),
            );
            let _call = in_mod("api-only");
            let mut rgba = GREEN.repeat(64 * 64);
            for y in 8..16 {
                for x in 40..48 {
                    let at = (y * 64 + x) * 4;
                    rgba[at..at + 4].copy_from_slice(&[255, 0, 255, 255]);
                }
            }
            game.create_dynamic_texture(&skin, 64, 64, &rgba).unwrap();
            game.create_dynamic_texture(&wrong_size, 16, 16, &GREEN.repeat(16 * 16))
                .unwrap();
            assert_eq!(
                GameDrawContext::new(game, &mut refused).player_skin(
                    &wrong_size,
                    PlayerModel::Slim,
                    view
                ),
                Err(GuiPlayerSkinError::BadTexture),
            );
            assert!(refused.vertices.is_empty());

            let commands = game.dynamic_textures.take_commands();
            let draw = |model| {
                let mut batch = HudBatch::scratch(SIZE);
                batch.dynamic_commands = commands.clone();
                batch.dynamic_store = Some(Default::default());
                GameDrawContext::new(game, &mut batch)
                    .player_skin(&skin, model, view)
                    .unwrap();
                let pixels = render_hud(&batch, &game.gui.atlas, SIZE).expect("player skin draw");
                let colors = pixels.as_chunks::<4>().0;
                assert!(colors.iter().any(|p| p[1] > 80 && p[0] == 0));
                assert!(colors.iter().any(|p| p[0] > 80 && p[2] > 80 && p[1] == 0));
                assert_eq!(pixel(&pixels, 32, 58), BLACK, "box clipping");
                pixels
            };
            assert_ne!(draw(PlayerModel::Slim), draw(PlayerModel::Wide));
        });
    });
}

fn pixel(pixels: &[u8], x: u32, y: u32) -> [u8; 4] {
    pixels[((y * SIZE[0] + x) * 4) as usize..][..4]
        .try_into()
        .unwrap()
}

#[test]
#[ignore = "daily"]
fn a_mods_dynamic_texture_draws_under_its_id_until_it_is_freed() {
    let mods = vec![ModEntry::new("api-only", Box::new(ApiOnly))];
    with_mods(mods.into(), || {
        crate::game::native_entity_refs::tests::with_client_game(|game| {
            let (id, name) = (
                Identifier::parse("api-only:emoji/green").unwrap(),
                "api-only:emoji/green",
            );
            let rgba = GREEN.repeat(16 * 16);
            assert_eq!(
                game.create_dynamic_texture(&id, 16, 16, &rgba),
                Err(DynamicTextureError::NotOwned),
                "outside a mod's call no mod owns the id"
            );
            let _call = in_mod("api-only");
            game.create_dynamic_texture(&id, 16, 16, &rgba).unwrap();
            let rt = game.entity_solid(&id);
            assert_eq!(rt, game.entity_solid(&id), "render type is memoized");
            let mut batch = HudBatch::scratch(SIZE);
            batch.dynamic_commands = game.dynamic_textures.take_commands();
            batch.dynamic_store = Some(game.dynamic_textures.gpu_store());
            assert!(game.gui_sprite(&id).is_some());
            let (src, dst) = ([32.0, 0.0, 16.0, 16.0], [16.0, 16.0, 32.0, 32.0]);
            assert!(game.native_sprite(&mut batch, name, src, dst, None));
            let pixels = render_hud(&batch, &game.gui.atlas, SIZE).expect("software Vulkan draw");
            assert_eq!(pixel(&pixels, 32, 32), GREEN, "the mod's image");
            assert_eq!(pixel(&pixels, 4, 4), BLACK, "outside the sprite");
            game.free_dynamic_texture(&id).unwrap();
            let mut batch = HudBatch::scratch(SIZE);
            assert!(!game.native_sprite(&mut batch, name, src, dst, None));
        });
    });
}

#[test]
fn sprite_quad_maps_uvs_for_atlas_sprites_and_dynamic_textures() {
    use crate::game::native_hooks::draw_sprite_quad;
    use horizon_client::hud::{Blend, Rect, rgba};

    let mut atlas = horizon_client::hud::HudAtlas::boot();
    atlas.sprites.insert(
        "test:panel".into(),
        Rect {
            u0: 0.25,
            v0: 0.5,
            u1: 0.75,
            v1: 1.0,
            w: 32,
            h: 16,
        },
    );
    let mut textures = DynamicTextures::default();
    let canvas = Identifier::parse("api-only:canvas").unwrap();
    textures
        .create(
            &atlas,
            Some("api-only"),
            &canvas,
            [16, 16],
            &GREEN.repeat(16 * 16),
        )
        .unwrap();
    let handle = textures.lookup("api-only:canvas").unwrap().0;

    let corners = [[10.0, 0.0], [20.0, 10.0], [10.0, 20.0], [0.0, 10.0]];
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    // A GUI sprite maps unit UV corners into its atlas rect; the translation moves the corners.
    let mut batch = HudBatch::scratch(SIZE);
    assert!(draw_sprite_quad(
        &atlas,
        &textures,
        &mut batch,
        "test:panel",
        corners,
        uv,
        None,
        [5.0, 7.0],
    ));
    assert!(batch.blends.is_empty());
    let placed = [[15.0, 7.0], [25.0, 17.0], [15.0, 27.0], [5.0, 17.0]];
    let mapped = [[0.25, 0.5], [0.75, 0.5], [0.75, 1.0], [0.25, 1.0]];
    assert_eq!(batch.vertices.len(), 6);
    for (v, (pos, uv)) in batch.vertices.iter().zip([
        (placed[0], mapped[0]),
        (placed[1], mapped[1]),
        (placed[2], mapped[2]),
        (placed[0], mapped[0]),
        (placed[2], mapped[2]),
        (placed[3], mapped[3]),
    ]) {
        assert_eq!(v.pos, pos);
        assert_eq!(v.uv, uv);
        assert_eq!(v.color, u32::MAX);
    }

    // A live dynamic texture binds its texture, keeps fractional UVs and multiplies by the tint.
    let tint = 0x8033_4455;
    let cropped = [[0.5, 0.0], [1.0, 0.0], [1.0, 0.5], [0.5, 0.5]];
    let mut batch = HudBatch::scratch(SIZE);
    assert!(draw_sprite_quad(
        &atlas,
        &textures,
        &mut batch,
        "api-only:canvas",
        corners,
        cropped,
        Some(tint),
        [0.0, 0.0],
    ));
    assert_eq!(batch.vertices.len(), 6);
    assert_eq!(batch.blends.len(), 1);
    assert_eq!(batch.blends[0].0, 0..6);
    assert_eq!(batch.blends[0].1, Blend::DynamicTexture(handle));
    let [a, r, g, b] = tint.to_be_bytes();
    let color = rgba(r, g, b, a);
    for (i, v) in batch.vertices.iter().enumerate() {
        let corner = corners[[0, 1, 2, 0, 2, 3][i]];
        let uv = cropped[[0, 1, 2, 0, 2, 3][i]];
        assert_eq!(v.pos, corner);
        assert_eq!(v.uv, uv);
        assert_eq!(v.color, color);
    }

    // A live dynamic texture accepts UVs beyond one tile and keeps them for its sampler.
    let tiled = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
    let mut batch = HudBatch::scratch(SIZE);
    assert!(draw_sprite_quad(
        &atlas,
        &textures,
        &mut batch,
        "api-only:canvas",
        corners,
        tiled,
        None,
        [0.0, 0.0],
    ));
    assert_eq!(batch.vertices.len(), 6);
    assert_eq!(batch.blends.len(), 1);
    for (i, v) in batch.vertices.iter().enumerate() {
        assert_eq!(v.uv, tiled[[0, 1, 2, 0, 2, 3][i]]);
    }

    // Clipping an axis-aligned quad with non-affine UVs keeps the original triangles' UVs.
    let mut batch = HudBatch::scratch(SIZE);
    let full = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]];
    let non_affine = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]];
    assert!(draw_sprite_quad(
        &atlas,
        &textures,
        &mut batch,
        "test:panel",
        full,
        non_affine,
        None,
        [0.0, 0.0],
    ));
    batch.clip_since(0, 0.0, 0.0, 50.0, 50.0);
    assert!(!batch.vertices.is_empty());
    assert!(
        batch
            .vertices
            .iter()
            .all(|v| v.pos[0] >= 0.0 && v.pos[0] <= 50.0 && v.pos[1] >= 0.0 && v.pos[1] <= 50.0)
    );
    assert!(
        batch
            .vertices
            .iter()
            .filter(|v| v.pos == [50.0, 50.0])
            .all(|v| v.uv == [0.5, 0.75]),
        "a clipped non-affine quad must keep its triangle UVs: {:?}",
        batch
            .vertices
            .iter()
            .map(|v| (v.pos, v.uv))
            .collect::<Vec<_>>()
    );

    // A GUI sprite refuses UVs outside its atlas rect instead of sampling neighboring sprites.
    let crossing = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];
    let mut batch = HudBatch::scratch(SIZE);
    for span in [crossing, [[-0.1, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]] {
        assert!(!draw_sprite_quad(
            &atlas,
            &textures,
            &mut batch,
            "test:panel",
            corners,
            span,
            None,
            [0.0, 0.0],
        ));
    }
    assert!(batch.vertices.is_empty() && batch.blends.is_empty());

    // Unknown or freed sprites and non-finite coordinates draw nothing.
    let mut batch = HudBatch::scratch(SIZE);
    let mut bad_corners = corners;
    bad_corners[1][0] = f32::NAN;
    let mut bad_uv = uv;
    bad_uv[2][1] = f32::INFINITY;
    for (name, c, u, translation) in [
        ("test:panel", bad_corners, uv, [0.0, 0.0]),
        ("test:panel", corners, bad_uv, [0.0, 0.0]),
        ("test:missing", corners, uv, [0.0, 0.0]),
        ("test:panel", corners, uv, [f32::NAN, 0.0]),
        ("api-only:canvas", corners, uv, [f32::INFINITY, 0.0]),
    ] {
        assert!(!draw_sprite_quad(
            &atlas,
            &textures,
            &mut batch,
            name,
            c,
            u,
            None,
            translation
        ));
    }
    assert!(batch.vertices.is_empty() && batch.blends.is_empty());
    textures.free(Some("api-only"), &canvas).unwrap();
    assert!(!draw_sprite_quad(
        &atlas,
        &textures,
        &mut batch,
        "api-only:canvas",
        corners,
        uv,
        None,
        [0.0, 0.0],
    ));
}
