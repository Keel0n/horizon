//! A variable hides a struct type of the same name for the rest of its scope (GLSL 4.60, 4.2.2).
//! Complementary Reimagined's world-space reflections declare `faceData faceData = ...` (#23888).

fn parse(source: &str) -> Result<naga::Module, naga::front::glsl::ParseErrors> {
    naga::front::glsl::Frontend::default().parse(
        &naga::front::glsl::Options::from(naga::ShaderStage::Fragment),
        source,
    )
}

fn check(main: &str) {
    let source = format!(
        "#version 450\nlayout(location = 0) out vec4 color;\n\
         struct face {{ vec3 tint; vec2 light; }};\n\
         face load(float x) {{ return face(vec3(x), vec2(x)); }}\n\
         void main() {{\n{main}\n}}\n"
    );
    let module = parse(&source).unwrap_or_else(|e| panic!("{main}\n{e:?}"));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{main}\n{e:?}"));
}

#[test]
fn a_variable_named_as_its_struct_is_read_and_written() {
    check(
        "face face = load(0.5);\n\
         if (face.tint.z < 0.1) discard;\n\
         face.light = face.light * 2.0;\n\
         color = vec4(face.tint, face.light.x);",
    );
}

#[test]
fn the_type_is_back_after_the_variables_scope() {
    check(
        "{ face face = load(0.5); color = vec4(face.tint, 1.0); }\n\
         face other = face(vec3(1.0), vec2(0.0));\n\
         color += vec4(other.tint, 0.0);",
    );
}
