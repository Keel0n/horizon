//! A `#[test]` for crates with thousands of daily tests (`#[ignore = "daily"]`, `tools/ci/ignored-tests/README.md`).
//!
//! It is the standard `#[test]`, unless the build sets `HORIZON_SKIP_DAILY_TESTS=1`, as the pull request checks do: they
//! never run a daily test. The compiler still checks a daily test then, so a change that breaks one fails as before, but
//! generates no code for it. The test stays listed as ignored, and one run anyway fails and says how to build it. The
//! daily run doesn't set the variable.
#![forbid(unsafe_code)]

use proc_macro::{Delimiter, Group, TokenStream, TokenTree};

/// The standard `#[test]`, or a stand-in for a daily one when the build leaves those out.
///
/// Either way a daily test needs a test's signature:
///
/// ```compile_fail,test_harness
/// #[horizon_test_macros::test]
/// #[ignore = "daily"]
/// fn takes_an_argument(_: i32) {}
/// ```
///
/// ```compile_fail,test_harness
/// #[horizon_test_macros::test]
/// #[ignore = "daily"]
/// fn returns_a_number() -> u32 {
///     0
/// }
/// ```
///
/// ```compile_fail,test_harness
/// #[horizon_test_macros::test]
/// #[ignore = "daily"]
/// #[should_panic]
/// fn panics_and_never_returns() -> ! {
///     panic!()
/// }
/// ```
///
/// ```compile_fail,test_harness
/// #[horizon_test_macros::test]
/// #[ignore = "daily"]
/// #[cfg_attr(all(), should_panic)]
/// fn panics_with_a_result() -> Result<(), String> {
///     panic!()
/// }
/// ```
///
/// ```test_harness
/// #[horizon_test_macros::test]
/// #[ignore = "daily"]
/// #[should_panic]
/// extern "C-unwind" fn panics_with_another_abi() {
///     panic!()
/// }
/// ```
///
/// ```test_harness
/// #[horizon_test_macros::test]
/// #[ignore = "daily"]
/// fn returns_an_impl_trait() -> Result<impl std::process::Termination, String> {
///     Ok(())
/// }
/// ```
#[proc_macro_attribute]
pub fn test(_: TokenStream, item: TokenStream) -> TokenStream {
    if cfg!(skip_daily_tests)
        && let Some(stand_in) = daily_stand_in(item.clone())
    {
        return stand_in;
    }
    let mut out = parsed("#[::core::prelude::v1::test]");
    out.extend(item);
    out
}

fn parsed(source: &str) -> TokenStream {
    source.parse().expect("valid tokens")
}

/// For an `item` with `#[ignore = "daily"]`: an ignored test of its name that holds it as an unused function, and fails.
///
/// Only for a plain `fn name() {}` with no attributes but those named below, as nearly all are. The rest is `None`, so
/// that the standard `#[test]` accepts or refuses it: a daily test built for nothing is better than one judged
/// differently here.
fn daily_stand_in(item: TokenStream) -> Option<TokenStream> {
    let mut daily = false;
    let mut out = parsed("#[::core::prelude::v1::test] #[ignore = \"daily\"]");
    let mut tokens = item.into_iter().peekable();
    while tokens
        .peek()
        .is_some_and(|token| matches!(token, TokenTree::Punct(mark) if mark.as_char() == '#'))
    {
        let attribute = [tokens.next()?, tokens.next()?];
        let words: Vec<String> = match &attribute[1] {
            TokenTree::Group(group) if group.delimiter() == Delimiter::Bracket => group
                .stream()
                .into_iter()
                .map(|token| token.to_string())
                .collect(),
            _ => return None,
        };
        match words.first().map(String::as_str) {
            Some("ignore") if !daily && words[1..] == ["=", "\"daily\""] => daily = true,
            // On the stand-in these hold for the test inside too.
            Some("cfg" | "allow" | "expect" | "doc") => out.extend(attribute),
            _ => return None,
        }
    }
    if !daily {
        return None;
    }
    let function: Vec<TokenTree> = tokens.collect();
    let [
        TokenTree::Ident(keyword),
        name @ TokenTree::Ident(_),
        arguments @ TokenTree::Group(list),
        TokenTree::Group(body),
    ] = function.as_slice()
    else {
        return None;
    };
    if keyword.to_string() != "fn"
        || list.delimiter() != Delimiter::Parenthesis
        || !list.stream().is_empty()
        || body.delimiter() != Delimiter::Brace
    {
        return None;
    }
    out.extend(parsed("fn"));
    out.extend([name.clone(), arguments.clone()]);

    let mut held = parsed("#[allow(dead_code)]");
    held.extend(function);
    held.extend(parsed(
        "::core::panic!(\"this build left the daily tests out: set HORIZON_SKIP_DAILY_TESTS=0 to build and run them\")",
    ));
    out.extend([TokenTree::Group(Group::new(Delimiter::Brace, held))]);
    Some(out)
}
