//! Settings a mod declares for its page in Options > Mods (NeoForge's `ModConfigSpec`): the
//! game draws them with its own widgets and keeps the player's values; the mod reads them typed
//! (`ConfigClientHost::setting_bool` and its siblings), never as text it has to parse.

/// Longest setting key, in bytes.
pub const SETTING_KEY_MAX: usize = 64;

/// The longest a text setting, or one entry of a text list, may allow, in UTF-16 units.
pub const SETTING_TEXT_MAX: usize = 1024;

/// The most bytes a text list's file holds, its line breaks counted: a larger one would be left
/// out of what a mod reads while it registers.
const SETTING_LIST_BYTES: usize = 64 * 1024;

/// The most entries a text list holds. All of them together take at most 64 KiB.
pub const SETTING_LIST_MAX: usize = 64;

/// What a setting is, with its default.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub enum SettingKind {
    /// On or off.
    Toggle {
        /// The value before the player changes it.
        default: bool,
    },
    /// One of `options`, by index; each option is a translation key.
    Choice {
        /// The options' translation keys, in the order the button cycles through them.
        options: Vec<String>,
        /// The index picked before the player changes it.
        default: usize,
    },
    /// A number from `min` to `max` in steps of `step`, drawn as a slider.
    Range {
        /// The smallest value.
        min: f64,
        /// The largest value.
        max: f64,
        /// The distance between two values the slider stops at.
        step: f64,
        /// The value before the player changes it.
        default: f64,
    },
    /// A colour, `0xRRGGBB`, without alpha.
    Color {
        /// The colour before the player changes it.
        default: u32,
    },
    /// One line of text, typed into a field.
    #[wire(since = 6)]
    TextLine {
        /// The text before the player changes it.
        default: String,
        /// The longest it may be, in UTF-16 units, 1 to [`SETTING_TEXT_MAX`].
        max_len: usize,
    },
    /// Up to [`SETTING_LIST_MAX`] lines of text, drawn as rows the player adds and removes.
    #[wire(since = 6)]
    TextList {
        /// The entries before the player changes them.
        default: Vec<String>,
        /// The longest one entry may be, in UTF-16 units, 1 to [`SETTING_TEXT_MAX`].
        max_len: usize,
    },
}

/// A setting's value, as the game keeps it and the mod reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub enum SettingValue {
    /// A toggle's state.
    Toggle(bool),
    /// A choice's index.
    Choice(usize),
    /// A range's number.
    Range(f64),
    /// A colour, `0xRRGGBB`.
    Color(u32),
    /// A text or a list of texts. It holds nothing: read it with
    /// `ConfigClientHost::setting_text` or `setting_text_list`.
    #[wire(since = 6)]
    TextLine,
}

/// A setting a mod registers with `Registrar::register_setting`: its key (unique within the
/// mod), the translation keys of its label and tooltip, and what it is.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub struct SettingSpec {
    /// The setting's key within its mod (`zoom_speed`): `a-z`, `0-9`, `_`, `-` and `.`, at most
    /// [`SETTING_KEY_MAX`] bytes, dotted segments each non-empty (no leading dot, trailing dot or
    /// empty segment such as `render..fog`).
    pub key: String,
    /// The translation key of the label its row shows.
    pub label: String,
    /// The translation key of the tooltip its row shows, if any.
    pub tooltip: Option<String>,
    /// What it is, with its default.
    pub kind: SettingKind,
}

/// Why a setting was refused at registration.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub enum SettingError {
    /// The key is empty, too long, starts with `.`, has an empty segment or trailing dot, is
    /// also a dotted prefix of another of the mod's keys (or the reverse), or holds another
    /// character than `a-z`, `0-9`, `_`, `-` and `.`.
    InvalidKey(String),
    /// The mod registered a setting with this key already.
    Duplicate(String),
    /// The label (or an option of a choice) is empty.
    EmptyLabel,
    /// A choice has no options, or its default is not one of them.
    InvalidChoice,
    /// A range's `min` is not below its `max`, or a bound is not finite.
    EmptyRange,
    /// A range's `step` is zero, negative, not finite or wider than the range.
    InvalidStep,
    /// A range's default is outside `min..=max`, or a text's doesn't fit: its longest length
    /// is 0 or above [`SETTING_TEXT_MAX`], it is longer than that length, it holds a control
    /// character, or a list has more than [`SETTING_LIST_MAX`] entries.
    DefaultOutOfRange,
    /// A colour holds alpha or more than 24 bits.
    ColorAlpha,
}

impl std::fmt::Display for SettingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidKey(key) => write!(f, "invalid setting key {key:?}"),
            Self::Duplicate(key) => write!(f, "setting {key:?} is registered twice"),
            Self::EmptyLabel => f.write_str("a setting's label or option is empty"),
            Self::InvalidChoice => f.write_str("a choice needs options and a default among them"),
            Self::EmptyRange => f.write_str("a range needs finite bounds with min below max"),
            Self::InvalidStep => f.write_str("a range's step must be above zero and fit in it"),
            Self::DefaultOutOfRange => f.write_str("a setting's default is outside its bounds"),
            Self::ColorAlpha => f.write_str("a colour is 0xRRGGBB, without alpha"),
        }
    }
}

impl std::error::Error for SettingError {}

/// Why `Registrar::categorize_setting` refused a category. Its own type, not
/// [`SettingError`]: a variant added to `SettingError` would change that enum's
/// layout and break every already-published mod that calls `register_setting`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub enum CategorizeSettingError {
    /// No setting with this key is registered by the calling mod.
    UnknownSetting(String),
    /// The category is empty.
    EmptyCategory,
}

impl std::fmt::Display for CategorizeSettingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownSetting(key) => {
                write!(f, "no setting {key:?} is registered by this mod")
            }
            Self::EmptyCategory => f.write_str("a setting's category is empty"),
        }
    }
}

impl std::error::Error for CategorizeSettingError {}

/// Why `Registrar::show_setting_when_choice` refused a visibility rule. Its own type, not
/// [`SettingError`]: a variant added to `SettingError` would change that enum's layout and break
/// every already-published mod that calls `register_setting`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[derive(horizon_mod_api_macros::Wire)]
pub enum ShowSettingError {
    /// No setting with this key is registered by the calling mod.
    UnknownSetting(String),
    /// The controlling setting is the same setting or was not registered earlier than the
    /// controlled setting (which also prevents cycles).
    NotEarlier {
        /// The setting whose visibility is being configured.
        setting: String,
        /// The controlling setting key that was not registered earlier.
        when_key: String,
    },
    /// The required value does not fit the controlling setting's kind or bounds.
    InvalidValue,
}

impl std::fmt::Display for ShowSettingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownSetting(key) => {
                write!(f, "no setting {key:?} is registered by this mod")
            }
            Self::NotEarlier { setting, when_key } => {
                write!(
                    f,
                    "setting {when_key:?} must be registered earlier than {setting:?}"
                )
            }
            Self::InvalidValue => {
                f.write_str("the required value does not fit the controlling setting's kind")
            }
        }
    }
}

impl std::error::Error for ShowSettingError {}

impl SettingSpec {
    fn new(key: impl Into<String>, label: impl Into<String>, kind: SettingKind) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            tooltip: None,
            kind,
        }
    }

    /// An on/off setting.
    pub fn toggle(key: impl Into<String>, label: impl Into<String>, default: bool) -> Self {
        Self::new(key, label, SettingKind::Toggle { default })
    }

    /// One of `options` (translation keys), `default` being an index into them.
    pub fn choice<S: Into<String>>(
        key: impl Into<String>,
        label: impl Into<String>,
        options: impl IntoIterator<Item = S>,
        default: usize,
    ) -> Self {
        let options = options.into_iter().map(Into::into).collect();
        Self::new(key, label, SettingKind::Choice { options, default })
    }

    /// A number from `min` to `max` in steps of `step`.
    pub fn range(
        key: impl Into<String>,
        label: impl Into<String>,
        min: f64,
        max: f64,
        step: f64,
        default: f64,
    ) -> Self {
        let kind = SettingKind::Range {
            min,
            max,
            step,
            default,
        };
        Self::new(key, label, kind)
    }

    /// A colour, `0xRRGGBB`.
    pub fn color(key: impl Into<String>, label: impl Into<String>, default: u32) -> Self {
        Self::new(key, label, SettingKind::Color { default })
    }

    /// One line of text of at most `max_len` UTF-16 units.
    pub fn text(
        key: impl Into<String>,
        label: impl Into<String>,
        default: impl Into<String>,
        max_len: usize,
    ) -> Self {
        let default = default.into();
        Self::new(key, label, SettingKind::TextLine { default, max_len })
    }

    /// A list of texts of at most `max_len` UTF-16 units each.
    pub fn text_list<S: Into<String>>(
        key: impl Into<String>,
        label: impl Into<String>,
        default: impl IntoIterator<Item = S>,
        max_len: usize,
    ) -> Self {
        let default = default.into_iter().map(Into::into).collect();
        Self::new(key, label, SettingKind::TextList { default, max_len })
    }

    /// Sets the tooltip's translation key.
    pub fn tooltip(mut self, tooltip: impl Into<String>) -> Self {
        self.tooltip = Some(tooltip.into());
        self
    }

    /// Whether the registrar takes it: the key's form, a label, and a kind whose default fits.
    pub fn check(&self) -> Result<(), SettingError> {
        let key_ok = !self.key.is_empty()
            && self.key.len() <= SETTING_KEY_MAX
            && self.key.split('.').all(|segment| !segment.is_empty())
            && self
                .key
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_-.".contains(&b));
        if !key_ok {
            return Err(SettingError::InvalidKey(self.key.clone()));
        }
        if self.label.is_empty() {
            return Err(SettingError::EmptyLabel);
        }
        match &self.kind {
            SettingKind::Toggle { .. } => Ok(()),
            SettingKind::Choice { options, default } => {
                if options.iter().any(String::is_empty) {
                    Err(SettingError::EmptyLabel)
                } else if *default >= options.len() {
                    Err(SettingError::InvalidChoice)
                } else {
                    Ok(())
                }
            }
            SettingKind::Range {
                min,
                max,
                step,
                default,
            } => {
                if !(min.is_finite() && max.is_finite() && min < max) {
                    Err(SettingError::EmptyRange)
                } else if !(step.is_finite() && *step > 0.0 && *step <= max - min) {
                    Err(SettingError::InvalidStep)
                } else if !(min..=max).contains(&default) {
                    Err(SettingError::DefaultOutOfRange)
                } else {
                    Ok(())
                }
            }
            SettingKind::Color { default } if *default > 0xFF_FFFF => Err(SettingError::ColorAlpha),
            SettingKind::Color { .. } => Ok(()),
            SettingKind::TextLine { default, max_len } => {
                check_texts(std::slice::from_ref(default), *max_len)
            }
            SettingKind::TextList { default, max_len } => check_texts(default, *max_len),
        }
    }

    /// The default value.
    pub fn default_value(&self) -> SettingValue {
        match &self.kind {
            SettingKind::Toggle { default } => SettingValue::Toggle(*default),
            SettingKind::Choice { default, .. } => SettingValue::Choice(*default),
            SettingKind::Range { default, .. } => SettingValue::Range(*default),
            SettingKind::Color { default } => SettingValue::Color(*default),
            SettingKind::TextLine { .. } | SettingKind::TextList { .. } => SettingValue::TextLine,
        }
    }

    /// The value kept as `stored` (see [`SettingSpec::store`]), or the default when nothing is
    /// kept, or when what is kept isn't a value of this setting (another kind, out of range).
    pub fn read(&self, stored: Option<&str>) -> SettingValue {
        let stored = stored.map(str::trim);
        let value = match (&self.kind, stored) {
            (SettingKind::Toggle { .. }, Some("true")) => Some(SettingValue::Toggle(true)),
            (SettingKind::Toggle { .. }, Some("false")) => Some(SettingValue::Toggle(false)),
            (SettingKind::Choice { options, .. }, Some(text)) => text
                .parse::<usize>()
                .ok()
                .filter(|index| *index < options.len())
                .map(SettingValue::Choice),
            (SettingKind::Range { min, max, .. }, Some(text)) => text
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && (*min..=*max).contains(v))
                .map(SettingValue::Range),
            (SettingKind::Color { .. }, Some(text)) => text
                .strip_prefix('#')
                .filter(|hex| hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                .map(SettingValue::Color),
            _ => None,
        };
        value.unwrap_or_else(|| self.default_value())
    }

    /// A text setting's value kept as `stored`: the text itself, one trailing line break
    /// aside, or the default when nothing is kept or what is kept doesn't fit. None for
    /// another kind.
    pub fn read_text(&self, stored: Option<&str>) -> Option<String> {
        let SettingKind::TextLine { default, max_len } = &self.kind else {
            return None;
        };
        let stored = stored.map(|text| {
            let text = text.strip_suffix('\n').unwrap_or(text);
            text.strip_suffix('\r').unwrap_or(text)
        });
        Some(
            stored
                .filter(|text| text_fits(text, *max_len))
                .map_or_else(|| default.clone(), str::to_owned),
        )
    }

    /// A text list's entries kept as `stored`, one per line, or the default when nothing is
    /// kept or what is kept doesn't fit. None for another kind.
    pub fn read_text_list(&self, stored: Option<&str>) -> Option<Vec<String>> {
        let SettingKind::TextList { default, max_len } = &self.kind else {
            return None;
        };
        let stored: Option<Vec<String>> =
            stored.map(|text| text.lines().map(str::to_owned).collect());
        Some(
            stored
                .filter(|list| check_texts(list, *max_len).is_ok())
                .unwrap_or_else(|| default.clone()),
        )
    }

    /// How a text or text list setting keeps `entries` (a text's is its one entry). None for
    /// another kind, or entries that don't fit.
    pub fn store_texts(&self, entries: &[String]) -> Option<String> {
        match &self.kind {
            SettingKind::TextLine { max_len, .. } => match entries {
                [text] if text_fits(text, *max_len) => Some(text.clone()),
                _ => None,
            },
            SettingKind::TextList { max_len, .. } => check_texts(entries, *max_len)
                .is_ok()
                .then(|| entries.iter().map(|entry| format!("{entry}\n")).collect()),
            _ => None,
        }
    }

    /// How `value` is kept: the text [`SettingSpec::read`] gives back. None when `value` isn't
    /// one of this setting's (another kind, out of range).
    pub fn store(&self, value: SettingValue) -> Option<String> {
        let text = match (&self.kind, value) {
            (SettingKind::Toggle { .. }, SettingValue::Toggle(on)) => on.to_string(),
            (SettingKind::Choice { options, .. }, SettingValue::Choice(index))
                if index < options.len() =>
            {
                index.to_string()
            }
            (SettingKind::Range { min, max, .. }, SettingValue::Range(v))
                if v.is_finite() && (*min..=*max).contains(&v) =>
            {
                v.to_string()
            }
            (SettingKind::Color { .. }, SettingValue::Color(rgb)) if rgb <= 0xFF_FFFF => {
                format!("#{rgb:06x}")
            }
            _ => return None,
        };
        Some(text)
    }
}

/// Whether a text setting of longest length `max_len` can hold `text`.
fn text_fits(text: &str, max_len: usize) -> bool {
    text.encode_utf16().count() <= max_len && !text.chars().any(char::is_control)
}

fn check_texts(entries: &[String], max_len: usize) -> Result<(), SettingError> {
    let fits = (1..=SETTING_TEXT_MAX).contains(&max_len)
        && entries.len() <= SETTING_LIST_MAX
        && entries.iter().all(|entry| text_fits(entry, max_len))
        && entries.iter().map(|entry| entry.len() + 1).sum::<usize>() <= SETTING_LIST_BYTES;
    fits.then_some(()).ok_or(SettingError::DefaultOutOfRange)
}

// no wire: a mod-side builder; it produces SettingSpec values, which carry the wire shape.
/// One setting a [`SettingSpecBuilder`] built: the flat spec to register, plus the category
/// heading to give it, if it was declared inside a group.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BuiltSettingSpec {
    /// The flat setting spec, ready for `Registrar::register_setting`.
    pub spec: SettingSpec,
    /// The category heading's translation key for `Registrar::categorize_setting`, from the
    /// outermost group; `None` for a top-level setting.
    pub category: Option<String>,
}

impl BuiltSettingSpec {
    /// Sets the label's translation key verbatim.
    pub fn label(&mut self, label: impl Into<String>) -> &mut Self {
        self.spec.label = label.into();
        self
    }

    /// Sets the tooltip's translation key verbatim.
    pub fn tooltip(&mut self, tooltip: impl Into<String>) -> &mut Self {
        self.spec.tooltip = Some(tooltip.into());
        self
    }

    /// Clears the tooltip.
    pub fn no_tooltip(&mut self) -> &mut Self {
        self.spec.tooltip = None;
        self
    }
}

// no wire: a mod-side builder; it produces BuiltSettingSpec values, which carry the wire shape.
// exhaustive: its fields are private, so mods cannot build or destructure it
/// Builds flat [`SettingSpec`] values for a mod, deriving keys and translation keys from the
/// group path. Groups nest, and a leaf's first group becomes its category:
///
/// ```ignore
/// let mut builder = SettingSpecBuilder::new("mymod");
/// builder.group("render", |builder| {
///     builder.group("fog", |builder| {
///         builder.toggle("enabled", true);
///         builder.color("color", 0xC0D8FF);
///     });
///     builder.range("distance", 2.0, 32.0, 1.0, 12.0);
/// });
/// let built = builder.build();
/// ```
#[derive(Debug)]
pub struct SettingSpecBuilder {
    mod_id: String,
    path: Vec<String>,
    built: Vec<BuiltSettingSpec>,
}

impl SettingSpecBuilder {
    /// Starts a builder for `mod_id`.
    pub fn new(mod_id: impl Into<String>) -> Self {
        Self {
            mod_id: mod_id.into(),
            path: Vec::new(),
            built: Vec::new(),
        }
    }

    /// Declares settings under `name`, which prefixes their keys and becomes their category when
    /// outermost.
    pub fn group(&mut self, name: impl Into<String>, declare: impl FnOnce(&mut Self)) -> &mut Self {
        self.path.push(name.into());
        declare(self);
        self.path.pop();
        self
    }

    /// Declares an on/off setting named `name`.
    pub fn toggle(&mut self, name: impl Into<String>, default: bool) -> &mut BuiltSettingSpec {
        let (key, label, category) = self.derived(name);
        let spec = SettingSpec::toggle(key, label, default);
        self.push(spec, category)
    }

    /// Declares a choice named `name` among `options` (translation keys), defaulting to
    /// `default`.
    pub fn choice<S: Into<String>>(
        &mut self,
        name: impl Into<String>,
        options: impl IntoIterator<Item = S>,
        default: usize,
    ) -> &mut BuiltSettingSpec {
        let (key, label, category) = self.derived(name);
        let spec = SettingSpec::choice(key, label, options, default);
        self.push(spec, category)
    }

    /// Declares a range named `name`.
    pub fn range(
        &mut self,
        name: impl Into<String>,
        min: f64,
        max: f64,
        step: f64,
        default: f64,
    ) -> &mut BuiltSettingSpec {
        let (key, label, category) = self.derived(name);
        let spec = SettingSpec::range(key, label, min, max, step, default);
        self.push(spec, category)
    }

    /// Declares a colour named `name`, `0xRRGGBB`.
    pub fn color(&mut self, name: impl Into<String>, default: u32) -> &mut BuiltSettingSpec {
        let (key, label, category) = self.derived(name);
        let spec = SettingSpec::color(key, label, default);
        self.push(spec, category)
    }

    /// Declares a text named `name`.
    pub fn text(
        &mut self,
        name: impl Into<String>,
        default: impl Into<String>,
        max_len: usize,
    ) -> &mut BuiltSettingSpec {
        let (key, label, category) = self.derived(name);
        let spec = SettingSpec::text(key, label, default, max_len);
        self.push(spec, category)
    }

    /// Declares a text list named `name`.
    pub fn text_list<S: Into<String>>(
        &mut self,
        name: impl Into<String>,
        default: impl IntoIterator<Item = S>,
        max_len: usize,
    ) -> &mut BuiltSettingSpec {
        let (key, label, category) = self.derived(name);
        let spec = SettingSpec::text_list(key, label, default, max_len);
        self.push(spec, category)
    }

    /// The built settings in declaration order.
    pub fn build(self) -> Vec<BuiltSettingSpec> {
        self.built
    }

    fn derived(&self, name: impl Into<String>) -> (String, String, Option<String>) {
        let mut segments = self.path.clone();
        segments.push(name.into());
        let key = segments.join(".");
        let label = format!("{}.setting.{key}", self.mod_id);
        let category = self
            .path
            .first()
            .map(|outer| format!("{}.setting.{outer}", self.mod_id));
        (key, label, category)
    }

    fn push(&mut self, spec: SettingSpec, category: Option<String>) -> &mut BuiltSettingSpec {
        let tooltip = format!("{}.tooltip", spec.label);
        let spec = spec.tooltip(tooltip);
        self.built.push(BuiltSettingSpec { spec, category });
        self.built.last_mut().expect("just pushed a setting")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_setting_that_cannot_work_is_refused_with_its_reason() {
        let range =
            |min, max, step, default| SettingSpec::range("speed", "l", min, max, step, default);
        assert_eq!(
            range(1.0, 1.0, 0.1, 1.0).check(),
            Err(SettingError::EmptyRange)
        );
        assert_eq!(
            range(2.0, 1.0, 0.1, 1.5).check(),
            Err(SettingError::EmptyRange)
        );
        assert_eq!(
            range(0.0, f64::INFINITY, 1.0, 0.0).check(),
            Err(SettingError::EmptyRange)
        );
        assert_eq!(
            range(0.0, 1.0, 0.0, 0.5).check(),
            Err(SettingError::InvalidStep)
        );
        assert_eq!(
            range(0.0, 1.0, -0.5, 0.5).check(),
            Err(SettingError::InvalidStep)
        );
        assert_eq!(
            range(0.0, 1.0, 5.0, 0.5).check(),
            Err(SettingError::InvalidStep)
        );
        assert_eq!(range(0.0, 1.0, 1.0, 0.5).check(), Ok(()));
        assert_eq!(
            range(0.0, 1.0, 0.1, 1.5).check(),
            Err(SettingError::DefaultOutOfRange)
        );
        assert_eq!(range(0.0, 1.0, 0.1, 1.0).check(), Ok(()));
        assert_eq!(
            SettingSpec::color("c", "l", 0xFF00_0000).check(),
            Err(SettingError::ColorAlpha)
        );
        assert_eq!(SettingSpec::color("c", "l", 0xFF_FFFF).check(), Ok(()));
        assert_eq!(
            SettingSpec::choice("m", "l", ["a", "b"], 2).check(),
            Err(SettingError::InvalidChoice)
        );
        assert_eq!(
            SettingSpec::choice("m", "l", Vec::<String>::new(), 0).check(),
            Err(SettingError::InvalidChoice)
        );
        assert_eq!(
            SettingSpec::choice("m", "l", ["a", ""], 0).check(),
            Err(SettingError::EmptyLabel)
        );
        assert_eq!(
            SettingSpec::toggle("on", "", true).check(),
            Err(SettingError::EmptyLabel)
        );
        for key in [
            "",
            ".hidden",
            "render..fog",
            "render.fog.",
            "..",
            "render.",
            "../up",
            "Zoom",
            "a/b",
            &"k".repeat(SETTING_KEY_MAX + 1),
        ] {
            let refused = SettingSpec::toggle(key, "l", true).check();
            assert_eq!(
                refused,
                Err(SettingError::InvalidKey(key.to_string())),
                "{key:?}"
            );
        }
        assert_eq!(
            SettingSpec::toggle("zoom_speed-2.x", "l", true).check(),
            Ok(())
        );
        assert_eq!(
            SettingSpec::toggle("render.fog.enabled", "l", true).check(),
            Ok(())
        );
    }

    #[test]
    fn a_kept_value_reads_back_and_anything_else_reads_as_the_default() {
        let toggle = SettingSpec::toggle("on", "l", true);
        let choice = SettingSpec::choice("mode", "l", ["a", "b", "c"], 1);
        let range = SettingSpec::range("speed", "l", 0.5, 4.0, 0.5, 1.0);
        let color = SettingSpec::color("tint", "l", 0x33_66CC);
        let values = [
            (&toggle, SettingValue::Toggle(false)),
            (&choice, SettingValue::Choice(2)),
            (&range, SettingValue::Range(2.5)),
            (&color, SettingValue::Color(0xAB_CDEF)),
        ];
        for (spec, value) in values {
            let kept = spec.store(value).expect("a value of the setting is kept");
            assert_eq!(spec.read(Some(&kept)), value);
            assert_eq!(spec.read(None), spec.default_value());
            assert_eq!(spec.read(Some("garbage")), spec.default_value());
        }
        assert_eq!(choice.read(Some("3")), SettingValue::Choice(1));
        assert_eq!(range.read(Some("9.0")), SettingValue::Range(1.0));
        assert_eq!(range.read(Some("NaN")), SettingValue::Range(1.0));
        assert_eq!(color.read(Some("#12345")), SettingValue::Color(0x33_66CC));
        assert_eq!(color.read(Some("#+12345")), SettingValue::Color(0x33_66CC));
        assert_eq!(toggle.store(SettingValue::Choice(0)), None);
        assert_eq!(range.store(SettingValue::Range(4.5)), None);
        assert_eq!(color.store(SettingValue::Color(0x0100_0000)), None);
    }

    #[test]
    fn texts_keep_what_fits_and_read_anything_else_as_the_default() {
        let text = SettingSpec::text("prefix", "l", "[a]", 4);
        let list = SettingSpec::text_list("skip", "l", ["stone"], 6);
        assert_eq!(text.check(), Ok(()));
        assert_eq!(list.check(), Ok(()));
        for (default, max_len) in [("", 0), ("abcde", 4), ("a\nb", 4)] {
            assert_eq!(
                SettingSpec::text("t", "l", default, max_len).check(),
                Err(SettingError::DefaultOutOfRange)
            );
        }
        assert_eq!(
            SettingSpec::text("t", "l", "", SETTING_TEXT_MAX + 1).check(),
            Err(SettingError::DefaultOutOfRange)
        );
        assert_eq!(text.read(Some("x")), SettingValue::TextLine);
        assert_eq!(text.read_text(None).as_deref(), Some("[a]"));
        assert_eq!(text.read_text(Some(" b \r\n")).as_deref(), Some(" b "));
        assert_eq!(text.read_text(Some("")).as_deref(), Some(""));
        assert_eq!(text.read_text(Some("abcde")).as_deref(), Some("[a]"));
        assert_eq!(list.read_text(Some("x")), None);
        for entries in [
            vec![],
            vec![String::new()],
            vec!["dirt".into(), "sand".into()],
        ] {
            let kept = list
                .store_texts(&entries)
                .expect("entries that fit are kept");
            assert_eq!(list.read_text_list(Some(&kept)), Some(entries));
        }
        let default = Some(vec!["stone".to_owned()]);
        assert_eq!(list.read_text_list(None), default);
        assert_eq!(list.read_text_list(Some("toolongentry")), default);
        assert_eq!(
            list.store_texts(&vec![String::new(); SETTING_LIST_MAX + 1]),
            None
        );
        assert_eq!(text.store_texts(&[]), None);
        let long = SettingSpec::text_list("long", "a.long", [""; 0], SETTING_TEXT_MAX);
        let mut entries = vec!["a".repeat(SETTING_TEXT_MAX); SETTING_LIST_MAX - 1];
        assert!(long.store_texts(&entries).is_some());
        entries.push("a".repeat(SETTING_TEXT_MAX));
        assert_eq!(long.store_texts(&entries), None, "more than 64 KiB");
        assert_eq!(text.store(SettingValue::TextLine), None);
    }

    #[test]
    fn an_old_sdk_payload_still_decodes() {
        use crate::wire::{Reader, Wire, Writer};

        // The exact bytes an old-SDK mod sends for `SettingSpec::toggle("on", "test.on", true)`:
        // key "on", label "test.on", tooltip None, kind Toggle { default: true } — four fields
        // and nothing else. A field added to `SettingSpec` would break this decode, and break
        // every already-published WASM mod that registers a setting, so the shape stays pinned.
        let old = [
            0x02, 0x00, 0x00, 0x00, 0x6f, 0x6e, // "on"
            0x07, 0x00, 0x00, 0x00, 0x74, 0x65, 0x73, 0x74, 0x2e, 0x6f, 0x6e, // "test.on"
            0x00, // tooltip: None
            0x00, 0x00, 0x00, 0x00, // kind: Toggle
            0x01, // default: true
        ];
        let spec = SettingSpec::toggle("on", "test.on", true);
        let mut reader = Reader::new(&old);
        assert_eq!(
            SettingSpec::take(&mut reader).expect("an old payload decodes"),
            spec
        );
        assert!(
            reader.rest().is_empty(),
            "the payload holds nothing beyond the four fields"
        );
        // The struct's own encoding is exactly those bytes: its wire shape is the old one.
        let mut writer = Writer::new();
        spec.put(&mut writer);
        assert_eq!(writer.bytes(), old.as_slice());
    }

    #[test]
    fn nested_groups_build_flat_specs_in_declaration_order() {
        let mut builder = SettingSpecBuilder::new("mymod");
        builder.group("render", |builder| {
            builder.group("fog", |builder| {
                builder.toggle("enabled", true);
                builder.color("color", 0xC0D8FF);
            });
            builder.range("distance", 2.0, 32.0, 1.0, 12.0);
        });
        builder.group("empty", |_| {});
        builder.range("zoom_speed", 0.5, 4.0, 0.5, 1.0);
        let built = builder.build();
        let keys: Vec<&str> = built.iter().map(|b| b.spec.key.as_str()).collect();
        assert_eq!(
            keys,
            [
                "render.fog.enabled",
                "render.fog.color",
                "render.distance",
                "zoom_speed"
            ]
        );
        for b in &built {
            assert_eq!(b.spec.label, format!("mymod.setting.{}", b.spec.key));
            assert_eq!(
                b.spec.tooltip.as_deref(),
                Some(format!("{}.tooltip", b.spec.label).as_str())
            );
            assert_eq!(b.spec.check(), Ok(()));
        }
        let categories: Vec<Option<&str>> = built.iter().map(|b| b.category.as_deref()).collect();
        assert_eq!(
            categories,
            [
                Some("mymod.setting.render"),
                Some("mymod.setting.render"),
                Some("mymod.setting.render"),
                None
            ]
        );
        assert_eq!(built[0].spec.kind, SettingKind::Toggle { default: true });
        assert_eq!(built[1].spec.kind, SettingKind::Color { default: 0xC0D8FF });
        assert_eq!(
            built[2].spec.kind,
            SettingKind::Range {
                min: 2.0,
                max: 32.0,
                step: 1.0,
                default: 12.0,
            }
        );
        assert_eq!(
            built[3].spec.kind,
            SettingKind::Range {
                min: 0.5,
                max: 4.0,
                step: 0.5,
                default: 1.0,
            }
        );
    }

    #[test]
    fn leaf_overrides_win_over_derivation() {
        let mut builder = SettingSpecBuilder::new("mymod");
        builder.toggle("one", true).label("custom.label");
        builder.toggle("two", false).tooltip("custom.tip");
        builder.toggle("three", true).no_tooltip();
        builder.choice("mode", ["a.one", "b.two"], 1);
        let built = builder.build();
        assert_eq!(built[0].spec.label, "custom.label");
        assert_eq!(
            built[0].spec.tooltip.as_deref(),
            Some("mymod.setting.one.tooltip")
        );
        assert_eq!(built[1].spec.label, "mymod.setting.two");
        assert_eq!(built[1].spec.tooltip.as_deref(), Some("custom.tip"));
        assert_eq!(built[2].spec.label, "mymod.setting.three");
        assert_eq!(built[2].spec.tooltip, None);
        assert_eq!(built[3].spec.label, "mymod.setting.mode");
        assert_eq!(
            built[3].spec.kind,
            SettingKind::Choice {
                options: vec!["a.one".to_string(), "b.two".to_string()],
                default: 1,
            }
        );
    }

    #[test]
    fn duplicates_clashes_and_overlong_keys_are_left_for_check_and_registration() {
        let mut duplicates = SettingSpecBuilder::new("mymod");
        duplicates.toggle("same", true);
        duplicates.toggle("same", false);
        let built = duplicates.build();
        assert_eq!(built.len(), 2);
        assert_eq!(built[0].spec.key, "same");
        assert_eq!(built[1].spec.key, "same");
        assert_eq!(built[0].spec.check(), Ok(()));
        assert_eq!(built[1].spec.check(), Ok(()));

        let mut clash = SettingSpecBuilder::new("mymod");
        clash.toggle("render", true);
        clash.group("render", |builder| {
            builder.toggle("fog", true);
        });
        let built = clash.build();
        let keys: Vec<&str> = built.iter().map(|b| b.spec.key.as_str()).collect();
        assert_eq!(keys, ["render", "render.fog"]);
        assert_eq!(built[0].spec.check(), Ok(()));
        assert_eq!(built[1].spec.check(), Ok(()));

        let outer = "a".repeat(40);
        let inner = "b".repeat(40);
        let full_key = format!("{outer}.{inner}");
        assert!(full_key.len() > SETTING_KEY_MAX);
        let mut overlong = SettingSpecBuilder::new("mymod");
        overlong.group(outer, |builder| {
            builder.toggle(inner, true);
        });
        let built = overlong.build();
        assert_eq!(built.len(), 1);
        assert_eq!(built[0].spec.key, full_key);
        assert_eq!(
            built[0].spec.check(),
            Err(SettingError::InvalidKey(full_key))
        );
    }
}
