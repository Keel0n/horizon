use super::*;
#[test]
fn unsigned_profile_without_properties_omits_them() {
    let profile = ResolvedProfile {
        id: 0x0000_0001_0000_0002_0000_0003_0000_0004,
        name: "Steve".into(),
        properties: Vec::new(),
    };
    let tag = encode_profile(&profile);
    assert_eq!(snbt::to_snbt(&tag), "{id:[I;1,2,3,4],name:\"Steve\"}");
}
#[test]
fn properties_keep_the_signature_only_when_signed() {
    let profile = ResolvedProfile {
        id: 1,
        name: "Alex".into(),
        properties: vec![
            ("textures".into(), "v".into(), Some("s".into())),
            ("other".into(), "w".into(), None),
        ],
    };
    let tag = encode_profile(&profile);
    assert_eq!(
        snbt::to_snbt(&tag),
        "{id:[I;0,0,0,1],name:\"Alex\",properties:[{name:\"textures\",signature:\"s\",value:\"v\"},{name:\"other\",value:\"w\"}]}"
    );
}
