use super::*;
use mod_api::DrawContext;

/// The game's side: records each quad asked for and answers false for the missing sprite.
#[derive(Default)]
struct Draw {
    quads: Vec<(String, [[f32; 2]; 4], [[f32; 2]; 4], Option<u32>)>,
}
impl DrawContext for Draw {
    fn sprite_quad(
        &mut self,
        name: &str,
        corners: [[f32; 2]; 4],
        uv: [[f32; 2]; 4],
        tint: Option<u32>,
    ) -> bool {
        self.quads.push((name.to_owned(), corners, uv, tint));
        name != "api-only:missing"
    }
}

#[test]
fn wire_loopback_a_guests_sprite_quad_reaches_the_draw_context_and_its_answer_comes_back() {
    mod_api::__private::initialize().unwrap();
    let _phase = mod_api::__private::PhaseOwner::scope(mod_api::__private::ModPhase::World);
    let mut draw = Draw::default();
    let mut cx = Box::new(boundary::Cx::default());
    let mut frame = boundary::Frame::default();
    frame.set_draw_context_mut(&mut draw);
    cx.frames.push(frame);
    let pointer = &mut *cx as *mut boundary::Cx;
    guest::set_transport(Some(Rc::new(move |id, bytes| {
        let mut out = Writer::new();
        // SAFETY: the context and its frame outlive this synchronous transport.
        unsafe { boundary::serve(id, pointer, bytes, &mut out) }.unwrap();
        out.into_bytes()
    })));
    let corners = [[1.0, 2.0], [30.0, 4.0], [28.0, 20.0], [0.0, 18.0]];
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    assert!(guest::Guest.sprite_quad("api-only:map", corners, uv, Some(0x8033_4455)));
    assert!(!guest::Guest.sprite_quad("api-only:missing", corners, uv, None));
    guest::set_transport(None);
    drop(cx);
    assert_eq!(
        draw.quads,
        [
            ("api-only:map".into(), corners, uv, Some(0x8033_4455)),
            ("api-only:missing".into(), corners, uv, None),
        ]
    );
}
