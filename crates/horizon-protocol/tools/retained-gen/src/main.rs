//! Generate required owned-field traversals for manually declared packet values.
//! Run from the repository root. packet! and packet_enum! own their own traversal.
use quote::{format_ident, quote};
use std::{fs, path::PathBuf};
use syn::{Fields, Item};
const MARKER: &str =
    "// Generated retained-allocation traversals; regenerate with protocol-retained-gen.";

// Destructure every field so adding a field still requires regenerating the traversal.
fn traversal(fields: &Fields) -> (impl quote::ToTokens, impl quote::ToTokens) {
    let names: Vec<_> = fields
        .iter()
        .enumerate()
        .map(|(i, f)| {
            f.ident
                .clone()
                .unwrap_or_else(|| format_ident!("field_{i}"))
        })
        .collect();
    let pattern = match fields {
        Fields::Named(_) => quote! {{ #(#names),* }},
        Fields::Unnamed(_) => quote! {( #(#names),* )},
        Fields::Unit => quote! {},
    };
    let bytes = match names.split_first() {
        None => quote!(0usize),
        Some((first, rest)) => quote! {
            OwnedHeap::owned_heap_bytes(#first)
                #(.saturating_add(OwnedHeap::owned_heap_bytes(#rest)))*
        },
    };
    (pattern, bytes)
}

fn main() {
    let root = PathBuf::from("crates/horizon-protocol/src");
    let mut paths = vec![
        root.join("item.rs"),
        root.join("item/trim.rs"),
        root.join("item/custom.rs"),
        root.join("entity_data.rs"),
        root.join("chunk.rs"),
    ];
    fn collect(dir: PathBuf, paths: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect(path, paths);
            } else if path.extension().is_some_and(|x| x == "rs") {
                paths.push(path);
            }
        }
    }
    collect(root.join("packets"), &mut paths);
    for path in paths {
        if path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .contains("tests")
            || path.file_name().unwrap() == "registry.rs"
        {
            continue;
        }
        let original = fs::read_to_string(&path).unwrap();
        let original = if let Some((before, after)) = original.split_once(MARKER) {
            format!(
                "{}{}",
                before,
                after
                    .split_once("// End generated retained traversals.")
                    .map_or("", |(_, tail)| tail)
            )
        } else {
            original
        };
        let original = original.trim_end();
        let file = syn::parse_file(original).unwrap();
        let mut generated = quote! {};
        for item in file.items {
            let (name, arms) = match item {
                Item::Struct(s) if s.generics.params.is_empty() => {
                    let (pattern, bytes) = traversal(&s.fields);
                    (s.ident, quote! { let Self #pattern = self; #bytes })
                }
                Item::Enum(e) if e.generics.params.is_empty() => {
                    let variants = e.variants.iter().map(|v| {
                        let name = &v.ident;
                        let (pattern, bytes) = traversal(&v.fields);
                        quote! { Self::#name #pattern => #bytes }
                    });
                    (e.ident, quote! { match self { #(#variants),* } })
                }
                _ => continue,
            };
            if generated.is_empty() {
                generated.extend(quote! { use crate::retained::OwnedHeap; });
            }
            generated.extend(quote! { impl OwnedHeap for #name { fn owned_heap_bytes(&self) -> usize { #arms } } });
        }
        let at = original.find("\n#[cfg(test)]").unwrap_or(original.len());
        let (before, after) = original.split_at(at);
        fs::write(
            path,
            format!(
                "{before}\n\n{MARKER}\n{generated}\n// End generated retained traversals.\n{after}\n"
            ),
        )
        .unwrap();
    }
}
