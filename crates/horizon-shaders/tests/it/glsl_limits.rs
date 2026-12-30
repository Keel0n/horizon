//! What naga's GLSL frontend and its preprocessor (`third_party/pp-rs`) may spend on a shader. A
//! resource pack's core and post shaders reach them as the pack wrote them, and a server can send
//! the pack.

use horizon_shaders::parse_glsl;
use naga::front::glsl::{ErrorKind, Options, ParseErrors};
use pp_rs::token::PreprocessorError;

fn parse(head: &str) -> Result<naga::Module, ParseErrors> {
    parse_glsl(
        &Options::from(naga::ShaderStage::Fragment),
        &format!(
            "#version 450\n{head}\nlayout(location = 0) out vec4 color;\n\
             void main() {{ color = vec4(1.0); }}\n"
        ),
    )
}

/// Refused by the preprocessor's limits, and said once.
fn over_a_limit(head: &str) -> bool {
    let Err(refused) = parse(head) else {
        return false;
    };
    let limit = |kind: &ErrorKind| {
        matches!(
            kind,
            ErrorKind::PreprocessorError(PreprocessorError::RecursionLimitReached)
        )
    };
    refused.errors.iter().filter(|e| limit(&e.kind)).count() == 1
}

/// `#if` with `n` brackets, and with `n` `!`s.
fn conditions(n: usize) -> [String; 2] {
    [
        format!("#if {}1{}\n#endif", "(".repeat(n), ")".repeat(n)),
        format!("#if {}1\n#endif", "!".repeat(n)),
    ]
}

/// A macro called in its own argument, `n` deep.
fn calls(n: usize) -> String {
    let (open, close) = ("SAME(".repeat(n), ")".repeat(n));
    format!("#define SAME(x) x\nconst float value = {open}1.0{close};")
}

/// Macros of two uses of the one before, `n` of them: 2^n uses of `last`.
fn doubling(n: usize, last: &str) -> String {
    let mut head = format!("#define M0 {last}\n");
    for i in 1..=n {
        head += &format!("#define M{i} M{0} M{0}\n", i - 1);
    }
    head + &format!("M{n}\n")
}

#[test]
fn what_shaders_write_still_parses() {
    for head in conditions(40).into_iter().chain([
        calls(40),
        doubling(12, ""),
        // As long as a condition is, not as deep.
        format!("#if 1{}\n#endif", " && 1".repeat(5_000)),
    ]) {
        parse(&head).unwrap_or_else(|e| panic!("{head:.60}: {e:?}"));
    }
}

/// 64 brackets, operators or macro calls in each other are the most that parse.
#[test]
fn the_nesting_limit_is_exact() {
    let nested = |n| conditions(n).into_iter().chain([calls(n)]);
    for head in nested(64) {
        parse(&head).unwrap_or_else(|e| panic!("{head:.60}: {e:?}"));
    }
    for head in nested(65) {
        assert!(over_a_limit(&head), "{head:.60}");
    }
}

/// Each of these overflowed the parse's stack, which ends the game rather than the parse.
#[test]
fn a_condition_nested_past_the_limit_is_a_diagnostic() {
    let [brackets, nots] = conditions(100_000);
    assert!(over_a_limit(&brackets));
    assert!(over_a_limit(&nots));
    assert!(over_a_limit(&brackets.replace("#if", "#line")));
}

/// Each macro of a condition named by the next is read in a loop: a long chain is no nesting.
#[test]
fn a_chain_of_macros_in_a_condition_takes_no_stack() {
    let mut head = String::from("#define M0 1\n");
    for i in 1..=40_000 {
        head += &format!("#define M{i} M{}\n", i - 1);
    }
    parse(&(head + "#if M40000\n#endif")).unwrap_or_else(|e| panic!("{e:?}"));
}

#[test]
fn macro_calls_nested_past_the_limit_are_a_diagnostic() {
    assert!(over_a_limit(&calls(20_000)));
}

/// Under 1 KiB of macros: 2^40 uses, whether they leave tokens or nothing at all.
#[test]
fn macros_that_double_are_a_diagnostic() {
    for last in ["", ";"] {
        let head = doubling(40, last);
        assert!(head.len() < 1024);
        assert!(over_a_limit(&head), "{last:?}");
    }
}

/// `n` global variables and `n` functions after them.
fn globals_and_functions(n: usize) -> String {
    let globals = (0..n).map(|i| format!("float g{i};\n"));
    let functions = (0..n).map(|i| format!("void f{i}() {{}}\n"));
    globals.chain(functions).collect()
}

/// Every function takes an expression for each global before it: 10,000 of both, under 300 KiB,
/// did not finish in a minute.
#[test]
fn many_functions_with_many_globals_are_a_diagnostic() {
    parse(&globals_and_functions(400)).unwrap_or_else(|e| panic!("{e:?}"));
    let refused = parse(&globals_and_functions(10_000)).unwrap_err();
    assert!(
        (refused.errors.iter()).any(|e| matches!(e.kind, ErrorKind::FunctionGlobalsLimitExceeded))
    );
}
