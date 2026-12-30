//! ComponentSerialization.CODEC and Style.Serializer.MAP_CODEC decoding of
//! SNBT text components, with the data-fixer-upper error messages
//! (ComponentArgument, StyleArgument and component-valued item data).
use super::codec::{get, no_key, not_list, not_map};
use horizon_core::nbt::{Compound, Tag};

/// The longest error text [`decode`] writes, in bytes: what an NBT string can hold, so nothing
/// a player could be sent is cut. The errors of nested lists each quote all that is inside
/// them, so without a limit the text of one long command grows with its length times its depth.
const MESSAGE_LIMIT: usize = 65_535;

/// A DataResult error's message, written only when it is shown (DataResult keeps a
/// `Supplier<String>`): most are dropped by an `either` whose other side decodes.
enum Msg<'t> {
    Text(String),
    NotMap(&'t Tag),
    NotList(&'t Tag),
    Either(Box<(Msg<'t>, Msg<'t>)>),
    /// A list's element errors (newest first); `empty` when nothing in it decoded.
    List {
        errors: Vec<Msg<'t>>,
        empty: bool,
    },
}
impl From<&str> for Msg<'_> {
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}
impl From<String> for Msg<'_> {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}
impl Msg<'_> {
    /// Adds the message to `out`, stopping once that is past [`MESSAGE_LIMIT`].
    fn write(&self, out: &mut String) {
        if out.len() > MESSAGE_LIMIT {
            return;
        }
        match self {
            Self::Text(text) => out.push_str(text),
            Self::NotMap(t) => out.push_str(&not_map(t)),
            Self::NotList(t) => out.push_str(&not_list(t)),
            Self::Either(sides) => {
                out.push_str("Failed to parse either. First: ");
                sides.0.write(out);
                out.push_str("; Second: ");
                sides.1.write(out);
            }
            Self::List { errors, empty } => {
                for (i, error) in errors.iter().enumerate() {
                    if out.len() > MESSAGE_LIMIT {
                        return;
                    }
                    if i > 0 {
                        out.push_str("; ");
                    }
                    error.write(out);
                }
                if *empty {
                    out.push_str("; List must have contents");
                }
            }
        }
    }
    fn text(&self) -> String {
        const CUT: &str = "...";
        let mut out = String::new();
        self.write(&mut out);
        if out.len() > MESSAGE_LIMIT {
            out.truncate(out.floor_char_boundary(MESSAGE_LIMIT - CUT.len()));
            out.push_str(CUT);
        }
        out
    }
}

/// A DataResult error: its message and whether it carries a partial result.
struct E<'t> {
    msg: Msg<'t>,
    partial: bool,
}
type R<'t> = Result<(), E<'t>>;
fn err<'t>(msg: impl Into<Msg<'t>>) -> R<'t> {
    Err(E {
        msg: msg.into(),
        partial: false,
    })
}
fn partial<'t>(msg: impl Into<Msg<'t>>) -> R<'t> {
    Err(E {
        msg: msg.into(),
        partial: true,
    })
}
/// The DataFixerUpper either codec.
fn either<'t>(first: R<'t>, second: impl FnOnce() -> R<'t>) -> R<'t> {
    let a = match first {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };
    let b = match second() {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };
    if a.partial {
        return Err(a);
    }
    if b.partial {
        return Err(b);
    }
    err(Msg::Either(Box::new((a.msg, b.msg))))
}
fn is_string(t: &Tag) -> bool {
    matches!(t, Tag::String(_))
}
fn string(t: &Tag) -> R<'static> {
    if is_string(t) {
        Ok(())
    } else {
        err("Not a string")
    }
}
fn string_of(t: &Tag) -> Option<String> {
    match t {
        Tag::String(s) => Some(s.to_string_lossy()),
        _ => None,
    }
}
/// `ExtraCodecs.nonEmptyList(listOf(element))`: element errors (newest first), with the
/// decoded rest as partial. Each element is decoded once: a component's elements are
/// components, so a second pass here would double the work at every nesting level.
fn non_empty_list<'t>(t: &'t Tag, element: &dyn Fn(&'t Tag) -> R<'t>) -> R<'t> {
    let Tag::List(items) = t else {
        return err(Msg::NotList(t));
    };
    let mut errors = Vec::new();
    let mut decoded = 0;
    for i in items {
        match element(i) {
            Ok(()) => decoded += 1,
            Err(e) => errors.push(e.msg),
        }
    }
    if errors.is_empty() {
        return if decoded == 0 {
            err("List must have contents")
        } else {
            Ok(())
        };
    }
    errors.reverse();
    // The partial result is validated too.
    let empty = decoded == 0;
    Err(E {
        msg: Msg::List { errors, empty },
        partial: !empty,
    })
}
fn bool_value(t: &Tag) -> R<'static> {
    if super::codec::is_number(t) {
        Ok(())
    } else {
        err("Not a number")
    }
}
/// Identifier.CODEC.
pub fn identifier(t: &Tag) -> Result<(), String> {
    let Some(s) = string_of(t) else {
        return Err("Not a string".into());
    };
    let (ns, path) = match s.split_once(':') {
        Some(("", p)) => ("minecraft".to_owned(), p.to_owned()),
        Some((n, p)) => (n.to_owned(), p.to_owned()),
        None => ("minecraft".to_owned(), s.clone()),
    };
    let ns_ok = ns != ".."
        && ns
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '.' | '-'));
    if !ns_ok {
        return Err(format!(
            "Not a valid resource location: {s} Non [a-z0-9_.-] character in namespace of location: {ns}:{path}"
        ));
    }
    let path_ok = path.chars().all(|c| {
        c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '.' | '-' | '/')
    });
    if !path_ok {
        return Err(format!(
            "Not a valid resource location: {s} Non [a-z0-9/._-] character in path of location: {ns}:{path}"
        ));
    }
    Ok(())
}
/// TextColor.CODEC.
fn color(t: &Tag) -> R<'static> {
    let Some(s) = string_of(t) else {
        return partial("Not a string");
    };
    if let Some(hex) = s.strip_prefix('#') {
        let digits = hex.strip_prefix(['+', '-']).unwrap_or(hex);
        let valid = !digits.is_empty() && digits.chars().all(|c| c.is_ascii_hexdigit());
        return match i64::from_str_radix(hex, 16) {
            Ok(v) if valid && i32::try_from(v).is_ok() => {
                if (0..=0xFF_FFFF).contains(&v) {
                    Ok(())
                } else {
                    partial(format!("Color value out of range: {s}"))
                }
            }
            _ => partial(format!("Invalid color value: {s}")),
        };
    }
    if horizon_client_core::text::named_color(&s).is_some() {
        Ok(())
    } else {
        partial(format!("Invalid color name: {s}"))
    }
}
/// A KeyDispatch over an action enum (`Unknown element name:`), with
/// required fields per action and the action's own payload codec.
fn action_event(
    t: &Tag,
    actions: &[(&str, &[&str])],
    payload: &dyn Fn(&str, &Compound) -> R<'static>,
) -> R<'static> {
    let Tag::Compound(map) = t else {
        return partial(not_map(t));
    };
    let Some(action) = get(map, "action") else {
        return partial(no_key("action", t));
    };
    let Some(name) = string_of(action) else {
        return partial("Not a string");
    };
    let Some((_, fields)) = actions.iter().find(|(a, _)| *a == name) else {
        return partial(format!("Unknown element name: {name}"));
    };
    // The action is decoded (and filtered) before its value codec runs.
    payload(&name, map)?;
    for f in *fields {
        if get(map, f).is_none() {
            return partial(no_key(f, t));
        }
    }
    Ok(())
}
/// `Codec.INT` then `ExtraCodecs.POSITIVE_INT`'s range check.
fn positive_int(t: &Tag) -> R<'static> {
    let n = match t {
        Tag::Byte(v) => i64::from(*v),
        Tag::Short(v) => i64::from(*v),
        Tag::Int(v) => i64::from(*v),
        Tag::Long(v) => *v as i32 as i64,
        Tag::Float(v) => f32::from_bits(*v) as i32 as i64,
        Tag::Double(v) => f64::from_bits(*v) as i32 as i64,
        _ => return partial("Not a number"),
    };
    if n < 1 {
        return partial(format!("Value must be positive: {n}"));
    }
    Ok(())
}
/// `ExtraCodecs.UNTRUSTED_URI`: `Util.parseAndValidateUntrustedUri`, the
/// `URISyntaxException`'s message as the error.
fn untrusted_uri(t: &Tag) -> R<'static> {
    let Some(uri) = string_of(t) else {
        return partial("Not a string");
    };
    crate::uri::parse_untrusted_uri(&uri).or_else(partial)
}
/// `ClickEvent.Action.CODEC` (`filterForSerialization`) and each action's
/// value codec, before the field-presence check.
fn click_payload(action: &str, map: &Compound) -> R<'static> {
    match action {
        // `OPEN_FILE` is not allowed from a server: the action's own codec
        // is never reached.
        "open_file" => partial("Click event type not allowed: OPEN_FILE"),
        "open_url" => match get(map, "url") {
            Some(url) => untrusted_uri(url),
            None => Ok(()),
        },
        "change_page" => match get(map, "page") {
            Some(page) => positive_int(page),
            None => Ok(()),
        },
        _ => Ok(()),
    }
}
const CLICK_ACTIONS: &[(&str, &[&str])] = &[
    ("open_url", &["url"]),
    ("open_file", &["path"]),
    ("run_command", &["command"]),
    ("suggest_command", &["command"]),
    ("show_dialog", &["dialog"]),
    ("change_page", &["page"]),
    ("copy_to_clipboard", &["value"]),
    ("custom", &["id"]),
];
const HOVER_ACTIONS: &[(&str, &[&str])] = &[
    ("show_text", &["value"]),
    ("show_item", &["id"]),
    ("show_entity", &["id", "uuid"]),
];
/// Style.Serializer.MAP_CODEC (every field optional; errors keep a partial style).
fn style_fields(map: &Compound) -> R<'static> {
    if let Some(c) = get(map, "color") {
        color(c)?;
    }
    for key in [
        "bold",
        "italic",
        "underlined",
        "strikethrough",
        "obfuscated",
    ] {
        if let Some(v) = get(map, key)
            && bool_value(v).is_err()
        {
            return partial("Not a number");
        }
    }
    if let Some(v) = get(map, "click_event") {
        action_event(v, CLICK_ACTIONS, &click_payload)?;
    }
    if let Some(v) = get(map, "hover_event") {
        action_event(v, HOVER_ACTIONS, &|_, _| Ok(()))?;
    }
    if let Some(v) = get(map, "insertion")
        && !is_string(v)
    {
        return partial("Not a string");
    }
    if let Some(v) = get(map, "font")
        && let Err(m) = identifier(v)
    {
        return partial(m);
    }
    Ok(())
}
fn selector_string(t: &Tag) -> bool {
    let Some(s) = string_of(t) else { return false };
    let reg = super::args::Registries {
        permission: 4,
        ..Default::default()
    };
    let mut r = super::Reader::new(&s);
    super::selector::parse(&mut r, &reg, true).is_ok() && !r.can_read()
}
fn optional_component(map: &Compound, key: &str) -> bool {
    get(map, key).is_none_or(|v| component(v).is_ok())
}
/// The content codecs (PlainText, Translatable, Keybind, Score, Selector, Nbt, Object).
/// `separator_ok` is asked by two of them, and a separator is a component itself.
fn content(kind: &str, map: &Compound, separator_ok: &dyn Fn() -> bool) -> bool {
    match kind {
        "text" => get(map, "text").is_some_and(is_string),
        "translatable" => {
            get(map, "translate").is_some_and(is_string)
                && get(map, "fallback").is_none_or(is_string)
                && get(map, "with").is_none_or(|w| matches!(w, Tag::List(_)))
        }
        "keybind" => get(map, "keybind").is_some_and(is_string),
        "score" => match get(map, "score") {
            Some(Tag::Compound(s)) => {
                get(s, "name").is_some_and(is_string) && get(s, "objective").is_some_and(is_string)
            }
            _ => false,
        },
        "selector" => get(map, "selector").is_some_and(selector_string) && separator_ok(),
        "nbt" => {
            let path_ok = get(map, "nbt")
                .and_then(string_of)
                .is_some_and(|p| horizon_client_core::nbt_path::NbtPath::parse(&p).is_ok());
            let source = if let Some(e) = get(map, "entity") {
                selector_string(e)
            } else if let Some(b) = get(map, "block") {
                string_of(b).is_some_and(|s| {
                    let reg = super::args::Registries::default();
                    let mut r = super::Reader::new(&s);
                    super::ArgType::BlockPos.parse(&mut r, &reg).is_ok() && !r.can_read()
                })
            } else if let Some(s) = get(map, "storage") {
                identifier(s).is_ok()
            } else {
                false
            };
            path_ok && source && separator_ok()
        }
        "object" => {
            let kind = get(map, "object").and_then(string_of);
            let atlas = || {
                get(map, "sprite").is_some_and(|s| identifier(s).is_ok())
                    && get(map, "atlas").is_none_or(|a| identifier(a).is_ok())
            };
            let player = || get(map, "player").is_some();
            match kind.as_deref() {
                Some("atlas") => atlas(),
                Some("player") => player(),
                Some(_) => false,
                None => atlas() || player(),
            }
        }
        _ => false,
    }
}
const CONTENT_TYPES: [&str; 7] = [
    "text",
    "translatable",
    "keybind",
    "score",
    "selector",
    "nbt",
    "object",
];
fn full(t: &Tag) -> R<'_> {
    let Tag::Compound(map) = t else {
        return err(Msg::NotMap(t));
    };
    // Decoded once, whichever content kinds ask: a nested separator would
    // otherwise double the work at every level.
    let separator = std::cell::OnceCell::new();
    let separator_ok = || *separator.get_or_init(|| optional_component(map, "separator"));
    let contents_ok = if let Some(ty) = get(map, "type") {
        let Some(name) = string_of(ty) else {
            return err("Not a string");
        };
        if !CONTENT_TYPES.contains(&name.as_str()) {
            return err(format!("Unknown element id: {name}"));
        }
        content(&name, map, &separator_ok)
    } else {
        CONTENT_TYPES.iter().any(|k| content(k, map, &separator_ok))
    };
    if !contents_ok {
        return err("No matching codec found");
    }
    if let Some(extra) = get(map, "extra") {
        match non_empty_list(extra, &component) {
            Ok(()) => {}
            Err(e) => return partial(e.msg),
        }
    }
    style_fields(map)
}
fn component(t: &Tag) -> R<'_> {
    either(either(string(t), || non_empty_list(t, &component)), || {
        full(t)
    })
}
/// `ComponentSerialization.CODEC` on failure: the error message.
pub fn decode(t: &Tag) -> Result<(), String> {
    component(t).map_err(|e| e.msg.text())
}

/// Content kinds in the order vanilla's codec tries them without a `type`.
const JSON_KINDS: [&str; 7] = [
    "text",
    "translatable",
    "keybind",
    "score",
    "selector",
    "nbt",
    "object",
];
/// A JSON field that is there and not null: null counts as absent.
fn json_present<'a>(
    fields: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<&'a serde_json::Value> {
    fields.get(key).filter(|v| !v.is_null())
}
/// A JSON boolean style flag: `JsonOps` has no number-to-boolean coercion.
/// `Codec.INT` over `JsonOps`: a JSON number through `Number.intValue`.
fn json_int(v: &serde_json::Value) -> Option<i32> {
    // `Number.intValue` truncates toward zero, then narrows to the low
    // 32 bits: 4294967297 is page 1, not an error.
    let n = v.as_f64().filter(|n| n.is_finite())?.trunc();
    let narrowed = n.rem_euclid(4_294_967_296.0);
    Some(if narrowed >= 2_147_483_648.0 {
        (narrowed - 4_294_967_296.0) as i32
    } else {
        narrowed as i32
    })
}
fn json_bool(v: &serde_json::Value) -> Result<(), String> {
    v.as_bool()
        .map(|_| ())
        .ok_or_else(|| "Not a boolean".into())
}
fn json_identifier(v: &serde_json::Value) -> bool {
    v.as_str()
        .and_then(horizon_client_core::identifier::parse_identifier)
        .is_some()
}
fn json_selector(s: &str) -> bool {
    let reg = super::args::Registries {
        permission: 4,
        ..Default::default()
    };
    let mut r = super::Reader::new(s);
    super::selector::parse(&mut r, &reg, true).is_ok() && !r.can_read()
}
fn json_nbt_source(fields: &serde_json::Map<String, serde_json::Value>, key: &str) -> bool {
    let Some(value) = fields.get(key).and_then(serde_json::Value::as_str) else {
        return false;
    };
    match key {
        "entity" => json_selector(value),
        "block" => true,
        "storage" => horizon_client_core::identifier::parse_identifier(value).is_some(),
        _ => false,
    }
}
fn json_click(event: &serde_json::Value) -> Result<(), String> {
    let map = event.as_object().ok_or_else(|| not_map_json(event))?;
    let action = map
        .get("action")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "Missing or non-string click action".to_owned())?;
    if !CLICK_ACTIONS.iter().any(|(a, _)| *a == action) {
        return Err(format!("Unknown element name:{action}"));
    }
    let string_field = |key: &str| -> Result<&str, String> {
        map.get(key)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| format!("Missing or non-string {key}"))
    };
    match action {
        // `OPEN_FILE` is filtered out for remote components.
        "open_file" => return Err("Click event type not allowed: OPEN_FILE".into()),
        "open_url" => crate::uri::parse_untrusted_uri(string_field("url")?)?,
        "change_page" => {
            let page = map
                .get("page")
                .and_then(json_int)
                .ok_or_else(|| "Not a number".to_owned())?;
            if page < 1 {
                return Err(format!("Value must be positive: {page}"));
            }
        }
        "run_command" | "suggest_command" => {
            string_field("command")?;
        }
        "copy_to_clipboard" => {
            string_field("value")?;
        }
        "custom" => {
            if horizon_client_core::identifier::parse_identifier(string_field("id")?).is_none() {
                return Err("Not a valid resource location".into());
            }
            // The payload is arbitrary data; its nested codec is not checked.
        }
        // Known gap: `dialog` must be a non-null value; the dialog codec
        // itself is not validated here.
        "show_dialog" if map.get("dialog").is_none_or(serde_json::Value::is_null) => {
            return Err("Missing dialog".into());
        }
        _ => {}
    }
    Ok(())
}
fn not_map_json(v: &serde_json::Value) -> String {
    format!("Not a map: {v}")
}
fn json_hover(event: &serde_json::Value, depth: usize) -> Result<(), String> {
    let map = event.as_object().ok_or_else(|| not_map_json(event))?;
    let action = map
        .get("action")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "Missing or non-string hover action".to_owned())?;
    match action {
        "show_text" => {
            let value = json_present(map, "value").ok_or_else(|| "Missing value".to_owned())?;
            json_component(value, depth + 1)?;
        }
        "show_item" => {
            let id = map.get("id").ok_or_else(|| "Missing id".to_owned())?;
            if !json_identifier(id) {
                return Err("Not a valid resource location".into());
            }
            if let Some(count) = json_present(map, "count") {
                let count = json_int(count).ok_or_else(|| "Not a number".to_owned())?;
                if count < 1 {
                    return Err(format!("Value must be positive: {count}"));
                }
            }
            if let Some(components) = json_present(map, "components") {
                // Known gap: the item component families are not validated.
                if !components.is_object() {
                    return Err(not_map_json(components));
                }
            }
        }
        "show_entity" => {
            if !map.get("id").is_some_and(json_identifier) {
                return Err("Not a valid resource location".into());
            }
            let uuid = map.get("uuid").ok_or_else(|| "Missing uuid".to_owned())?;
            match uuid {
                serde_json::Value::String(s) => {
                    if horizon_client_core::uuid::uuid_from_text(s).is_none() {
                        return Err("Invalid UUID".into());
                    }
                }
                serde_json::Value::Array(words) if words.len() == 4 => {
                    for word in words {
                        json_int(word).ok_or_else(|| "Not a number".to_owned())?;
                    }
                }
                _ => return Err("Invalid UUID".into()),
            }
            if let Some(name) = json_present(map, "name") {
                json_component(name, depth + 1)?;
            }
        }
        _ => return Err(format!("Unknown element name:{action}")),
    }
    Ok(())
}
/// `Style.Serializer.MAP_CODEC` over JSON.
fn json_style(
    fields: &serde_json::Map<String, serde_json::Value>,
    depth: usize,
) -> Result<(), String> {
    for key in [
        "bold",
        "italic",
        "underlined",
        "strikethrough",
        "obfuscated",
    ] {
        if let Some(v) = json_present(fields, key) {
            json_bool(v)?;
        }
    }
    if let Some(v) = json_present(fields, "color") {
        let s = v.as_str().ok_or_else(|| "Not a string".to_owned())?;
        if !horizon_client_core::component::is_color(s) {
            return Err(format!("Invalid color name: {s}"));
        }
    }
    if let Some(v) = json_present(fields, "shadow_color")
        && horizon_client_core::component::shadow_color(v).is_none()
    {
        return Err("Invalid shadow color".into());
    }
    if let Some(v) = json_present(fields, "insertion") {
        v.as_str().ok_or_else(|| "Not a string".to_owned())?;
    }
    if let Some(v) = json_present(fields, "font")
        && horizon_client_core::text::font_id(v).is_none()
    {
        return Err("Not a valid resource location".into());
    }
    if let Some(v) = json_present(fields, "click_event") {
        json_click(v)?;
    }
    if let Some(v) = json_present(fields, "hover_event") {
        json_hover(v, depth)?;
    }
    if let Some(extra) = json_present(fields, "extra") {
        let items = extra
            .as_array()
            .filter(|items| !items.is_empty())
            .ok_or_else(|| "List must have contents".to_owned())?;
        for item in items {
            json_component(item, depth + 1)?;
        }
    }
    Ok(())
}
/// One content kind alone, as its `MapCodec` decodes it from JSON.
fn json_content(
    kind: &str,
    fields: &serde_json::Map<String, serde_json::Value>,
    depth: usize,
) -> Result<(), String> {
    let string = |key: &str| fields.get(key).and_then(serde_json::Value::as_str);
    match kind {
        "text" => {
            string("text").ok_or_else(|| "Missing or non-string text".to_owned())?;
        }
        "translatable" => {
            string("translate").ok_or_else(|| "Missing or non-string translate".to_owned())?;
            if let Some(with) = json_present(fields, "with") {
                let args = with.as_array().ok_or_else(|| not_list_json(with))?;
                for arg in args {
                    if arg.is_number() || arg.is_boolean() {
                        continue;
                    }
                    json_component(arg, depth + 1)?;
                }
            }
        }
        "keybind" => {
            string("keybind").ok_or_else(|| "Missing or non-string keybind".to_owned())?;
        }
        "score" => {
            let score = fields
                .get("score")
                .and_then(serde_json::Value::as_object)
                .ok_or_else(|| "Missing or non-object score".to_owned())?;
            if score
                .get("name")
                .and_then(serde_json::Value::as_str)
                .is_none()
                || score
                    .get("objective")
                    .and_then(serde_json::Value::as_str)
                    .is_none()
            {
                return Err("Missing or non-string score name/objective".into());
            }
        }
        "selector" => {
            let selector = string("selector").ok_or_else(|| "Missing selector".to_owned())?;
            if !json_selector(selector) {
                return Err("Invalid selector".into());
            }
            if let Some(separator) = json_present(fields, "separator") {
                json_component(separator, depth + 1)?;
            }
        }
        "nbt" => {
            let path = string("nbt").ok_or_else(|| "Missing nbt".to_owned())?;
            horizon_client_core::nbt_path::NbtPath::parse(path)
                .map_err(|_| "Invalid NBT path".to_owned())?;
            let source_ok = match json_present(fields, "source") {
                Some(serde_json::Value::String(source)) => {
                    matches!(source.as_str(), "entity" | "block" | "storage")
                        && json_nbt_source(fields, source)
                }
                Some(_) => false,
                None => ["entity", "block", "storage"]
                    .into_iter()
                    .any(|key| json_nbt_source(fields, key)),
            };
            if !source_ok {
                return Err("Invalid or missing NBT data source".into());
            }
            let flag = |key: &str| {
                json_present(fields, key)
                    .and_then(|v| horizon_client_core::component::style_flag(Some(v)))
            };
            if flag("interpret") == Some(true) && flag("plain") == Some(true) {
                return Err("interpret and plain cannot both be true".into());
            }
            // `separator` is lenient: an invalid separator is dropped, not
            // rejected.
        }
        "object" => {
            horizon_client_core::component::inline_object_fields(fields)
                .ok_or_else(|| "Invalid object component".to_owned())?;
            // The atlas form's sprite and atlas are identifiers, as the
            // SNBT gate already requires.
            if fields.get("object").and_then(|v| v.as_str()) == Some("atlas")
                || fields.contains_key("sprite")
            {
                for key in ["sprite", "atlas"] {
                    if let Some(value) = json_present(fields, key)
                        && !json_identifier(value)
                    {
                        return Err(format!("Invalid identifier: {value}"));
                    }
                }
            }
            if let Some(fallback) = json_present(fields, "fallback") {
                json_component(fallback, depth + 1)?;
            }
        }
        _ => return Err(format!("Unknown element id: {kind}")),
    }
    Ok(())
}
fn not_list_json(v: &serde_json::Value) -> String {
    format!("Not a list: {v}")
}
/// Recursion cap for pathological component nesting.
const JSON_DEPTH_LIMIT: usize = 512;
fn json_component(value: &serde_json::Value, depth: usize) -> Result<(), String> {
    if depth > JSON_DEPTH_LIMIT {
        return Err("Component nesting too deep".into());
    }
    match value {
        serde_json::Value::String(_) => Ok(()),
        serde_json::Value::Array(items) => {
            if items.is_empty() {
                return Err("List must have contents".into());
            }
            for item in items {
                json_component(item, depth + 1)?;
            }
            Ok(())
        }
        serde_json::Value::Object(fields) => {
            match fields.get("type") {
                None | Some(serde_json::Value::Null) => {
                    let mut last = String::from("No matching codec found");
                    let mut matched = false;
                    for kind in JSON_KINDS {
                        match json_content(kind, fields, depth) {
                            Ok(()) => {
                                matched = true;
                                break;
                            }
                            Err(e) => last = e,
                        }
                    }
                    if !matched {
                        return Err(last);
                    }
                }
                Some(serde_json::Value::String(kind)) => {
                    if !JSON_KINDS.contains(&kind.as_str()) {
                        return Err(format!("Unknown element id: {kind}"));
                    }
                    json_content(kind, fields, depth)?;
                }
                Some(_) => return Err("Not a string".into()),
            }
            json_style(fields, depth)
        }
        _ => Err("Not a component".into()),
    }
}
/// `ComponentSerialization.CODEC` on JSON (`JsonOps`): full-success semantics.
pub fn decode_json(value: &serde_json::Value) -> Result<(), String> {
    json_component(value, 0)
}
/// `Style.Serializer.CODEC`.
pub fn decode_style(t: &Tag) -> Result<(), String> {
    match t {
        Tag::Compound(map) => style_fields(map).map_err(|e| e.msg.text()),
        _ => Err(not_map(t)),
    }
}

#[cfg(test)]
mod tests {
    use super::decode;
    use crate::snbt::parse_fully;

    /// The reason the codec refuses `snbt`: the component codec is a nested
    /// `Codec.either`, so the innermost `Second:` is the click event's own.
    fn reason(snbt: &str) -> String {
        let message = decode(&parse_fully(snbt).unwrap()).unwrap_err();
        message.rsplit("Second: ").next().unwrap().to_owned()
    }

    /// ClickEvent.Action.CODEC (`filterForSerialization`), ExtraCodecs
    /// UNTRUSTED_URI and POSITIVE_INT refuse what vanilla refuses, with its
    /// message; the clicks a server may send still decode.
    #[test]
    fn a_click_event_payload_is_validated() {
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"open_file",path:"a"}}"#),
            "Click event type not allowed: OPEN_FILE"
        );
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"open_url",url:"file:///etc/passwd"}}"#),
            "Unsupported protocol in URI: file:///etc/passwd: file:///etc/passwd"
        );
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"open_url",url:"a.b"}}"#),
            "Missing protocol in URI: a.b: a.b"
        );
        // `new URI(uri)` refuses it before the protocol is checked.
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"open_url",url:"http://a b"}}"#),
            "Illegal character in authority at index 8: http://a b"
        );
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"open_url",url:"https://a.b/%zz"}}"#),
            "Malformed escape pair at index 12: https://a.b/%zz"
        );
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"open_url",url:"http://u[v]@[::1]/"}}"#),
            "Illegal character in user info at index 8: http://u[v]@[::1]/"
        );
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"open_url",url:"http://[::1]:9999999999/"}}"#),
            "Malformed port number at index 13: http://[::1]:9999999999/"
        );
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"open_url",url:"http://[::1]:12a3/"}}"#),
            "Illegal character in port number at index 15: http://[::1]:12a3/"
        );
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"open_url",url:"http://[::1%]/"}}"#),
            "scope id expected: http://[::1%]/"
        );
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"open_url",url:"http://[::1%a+b]/"}}"#),
            "Illegal character in scope id at index 13: http://[::1%a+b]/"
        );
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"change_page",page:0}}"#),
            "Value must be positive: 0"
        );
        assert_eq!(
            reason(r#"{text:"x",click_event:{action:"change_page",page:"2"}}"#),
            "Not a number"
        );
        assert_eq!(
            decode(
                &parse_fully(r#"{text:"x",click_event:{action:"open_url",url:"HTTPS://a.b"}}"#)
                    .unwrap()
            ),
            Ok(())
        );
        // A scoped IPv6 literal, and a port at (not over) `i32::MAX`, decode.
        for url in [
            "http://[::1%eth0]/",
            "http://[::1]:2147483647/",
            "http://[::1]:/",
        ] {
            let snbt = format!(r#"{{text:"x",click_event:{{action:"open_url",url:"{url}"}}}}"#);
            assert_eq!(decode(&parse_fully(&snbt).unwrap()), Ok(()), "{url}");
        }
    }

    /// `decode_json` is the JsonOps form: numbers and booleans are not
    /// components, style flags must be JSON booleans, and click/hover
    /// payloads decode with their own codecs.
    #[test]
    fn decode_json_rejects_what_the_component_codec_rejects() {
        let valid = [
            r#""plain""#,
            r#"{"text":"x","bold":true,"color":"red"}"#,
            r#"{"text":"x","shadow_color":[1.0,0.0,0.0,0.0]}"#,
            r#"{"translate":"k","with":[1,true,"s",{"text":"y"}]}"#,
            r#"{"selector":"@a","separator":", "}"#,
            r#"{"nbt":"foo.bar","storage":"minecraft:store"}"#,
            r#"{"object":"atlas","sprite":"minecraft:item/stone"}"#,
            r#"{"text":"x","click_event":{"action":"open_url","url":"https://example.com"}}"#,
            r#"{"text":"x","click_event":{"action":"change_page","page":2}}"#,
            r#"{"text":"x","hover_event":{"action":"show_text","value":{"text":"y"}}}"#,
            r#"{"text":"x","hover_event":{"action":"show_item","id":"minecraft:stone","count":2}}"#,
            r#"{"text":"x","hover_event":{"action":"show_entity","id":"minecraft:pig","uuid":[0,0,0,1],"name":"Pig"}}"#,
            r#"{"text":"x","font":"minecraft:alt"}"#,
            r#"{"type":"text","text":"x"}"#,
            r#"{"text":"x","color":null}"#,
        ];
        for json in valid {
            let value: serde_json::Value = serde_json::from_str(json).unwrap();
            assert_eq!(super::decode_json(&value), Ok(()), "{json}");
        }
        let invalid = [
            "{}",
            "[]",
            "42",
            "true",
            "null",
            r#"{"text":42}"#,
            r#"{"text":"x","bold":1}"#,
            r#"{"text":"x","color":"notacolor"}"#,
            r#"{"text":"x","extra":[]}"#,
            r#"{"translate":"k","with":[{}]}"#,
            r#"{"selector":"not a selector!"}"#,
            r#"{"nbt":"foo","storage":"Not An Id"}"#,
            r#"{"type":"bogus","text":"x"}"#,
            r#"{"text":"x","click_event":{"action":"open_file","path":"a"}}"#,
            r#"{"text":"x","click_event":{"action":"open_url","url":"file:///etc/passwd"}}"#,
            r#"{"text":"x","click_event":{"action":"change_page","page":0}}"#,
            r#"{"text":"x","click_event":{"action":"change_page","page":"2"}}"#,
            r#"{"text":"x","hover_event":{"action":"show_text","value":{}}}"#,
            r#"{"text":"x","hover_event":{"action":"show_item","id":"Not An Id"}}"#,
            r#"{"text":"x","hover_event":{"action":"show_entity","id":"minecraft:pig","uuid":"nope"}}"#,
            r#"{"text":"x","font":"Not An Id"}"#,
        ];
        for json in invalid {
            let value: serde_json::Value = serde_json::from_str(json).unwrap();
            assert!(super::decode_json(&value).is_err(), "{json}");
        }
    }
}

#[cfg(test)]
mod nesting_tests {
    use super::*;
    use std::cell::Cell;

    fn text(s: &str) -> Tag {
        Tag::String(s.into())
    }
    fn map<const N: usize>(fields: [(&str, Tag); N]) -> Tag {
        let mut map = Compound::default();
        for (key, value) in fields {
            map.insert(key.into(), value);
        }
        Tag::Compound(map)
    }

    /// Decodes `value` on its own thread, so a hang is a failure and not a stuck test run.
    fn decode_in_time(value: Tag) -> Result<(), String> {
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(move || send.send(decode(&value)))
            .unwrap();
        receive
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("a short nested component did not decode in 20 s")
    }

    #[test]
    fn each_list_element_is_decoded_once() {
        let calls = Cell::new(0);
        let list = Tag::List(vec![text("a"), Tag::Int(1), text("b")]);
        let result = non_empty_list(&list, &|t| {
            calls.set(calls.get() + 1);
            string(t)
        });
        assert_eq!(calls.get(), 3);
        let error = result.unwrap_err();
        assert!(error.partial);
        assert_eq!(error.msg.text(), "Not a string");
    }

    #[test]
    fn a_list_with_no_decoded_element_has_no_contents() {
        let list = Tag::List(vec![Tag::Int(1)]);
        let error = non_empty_list(&list, &|t| string(t)).unwrap_err();
        assert!(!error.partial);
        assert_eq!(error.msg.text(), "Not a string; List must have contents");
        let none = Tag::List(Vec::new());
        let error = non_empty_list(&none, &|t| string(t)).unwrap_err();
        assert_eq!(error.msg.text(), "List must have contents");
    }

    #[test]
    fn nested_failing_lists_decode_in_time() {
        let mut value = Tag::List(Vec::new());
        for _ in 0..60 {
            value = Tag::List(vec![value]);
        }
        assert!(decode_in_time(value).is_err());
    }

    #[test]
    fn a_nested_error_quotes_every_level() {
        let value = Tag::List(vec![Tag::List(vec![Tag::Int(1)])]);
        let of_one = "Failed to parse either. First: Failed to parse either. First: Not a string; \
                      Second: Not a list: 1; Second: Not a map: 1";
        let of_inner = format!(
            "Failed to parse either. First: Failed to parse either. First: Not a string; \
             Second: {of_one}; List must have contents; Second: Not a map: [1]"
        );
        assert_eq!(
            decode(&value).unwrap_err(),
            format!(
                "Failed to parse either. First: Failed to parse either. First: Not a string; \
                 Second: {of_inner}; List must have contents; Second: Not a map: [[1]]"
            )
        );
    }

    #[test]
    fn a_long_nested_error_is_cut() {
        let mut value = map([("a", text(&"\u{e9}".repeat(500_000)))]);
        for _ in 0..400 {
            value = Tag::List(vec![value]);
        }
        let message = decode_in_time(value).unwrap_err();
        assert!(message.len() <= MESSAGE_LIMIT, "{} bytes", message.len());
        assert!(message.ends_with("..."));
    }

    #[test]
    fn nested_failing_separators_decode_in_time() {
        let mut value = Tag::Int(1);
        for _ in 0..60 {
            value = map([
                ("selector", text("@s")),
                ("nbt", text("a")),
                ("storage", text("a:b")),
                ("separator", value),
            ]);
        }
        assert!(decode_in_time(value).is_err());
    }
}
