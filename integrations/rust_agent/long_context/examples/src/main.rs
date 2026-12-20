//! Read JSON strings, return top-level declaration, import and path evidence.
//! No compilation, macro expansion, build scripts or execution of corpus code.
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use syn::{Ident, Item, Path, UseTree, visit::Visit};

fn path_names(path: &Path) -> Vec<String> {
    path.segments.iter().map(|s| s.ident.to_string()).collect()
}

fn imports(tree: &UseTree, prefix: &[String], output: &mut Vec<Value>) {
    let (name, alias) = match tree {
        UseTree::Path(p) => {
            let mut next = prefix.to_vec();
            next.push(p.ident.to_string());
            return imports(&p.tree, &next, output);
        }
        UseTree::Group(g) => {
            for member in &g.items {
                imports(member, prefix, output);
            }
            return;
        }
        UseTree::Name(n) => (&n.ident, &n.ident),
        UseTree::Rename(r) => (&r.ident, &r.rename),
        UseTree::Glob(_) => return,
    };
    if name != "self" && alias != "_" {
        output.push(json!([prefix, name.to_string(), alias.to_string()]));
    }
}

#[derive(Default)]
struct Paths {
    uses: Vec<Value>,
    test: bool,
}

impl Paths {
    fn record(&mut self, path: &Path, kind: &str) {
        if path.leading_colon.is_some() {
            return;
        }
        if let Some(segment) = path.segments.last() {
            let kind = if self.test { "test_path" } else { kind };
            let pos = segment.ident.span().byte_range().start;
            self.uses.push(json!([path_names(path), kind, pos]));
        }
    }
}

impl<'ast> Visit<'ast> for Paths {
    fn visit_item_mod(&mut self, _: &'ast syn::ItemMod) {} // Different import scope.
    fn visit_item_use(&mut self, _: &'ast syn::ItemUse) {}
    fn visit_expr_path(&mut self, node: &'ast syn::ExprPath) {
        self.record(&node.path, "expression_path");
        syn::visit::visit_expr_path(self, node);
    }
    fn visit_expr_struct(&mut self, node: &'ast syn::ExprStruct) {
        self.record(&node.path, "struct_literal");
        syn::visit::visit_expr_struct(self, node);
    }
    fn visit_type_path(&mut self, node: &'ast syn::TypePath) {
        self.record(&node.path, "type_path");
        syn::visit::visit_type_path(self, node);
    }
    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        if let Some((None, path, _)) = &node.trait_ {
            self.record(path, "trait_impl");
        }
        syn::visit::visit_item_impl(self, node);
    }
}

fn facts(source: &str) -> syn::Result<Value> {
    let file = syn::parse_file(source)?;
    let mut decls = Vec::new();
    let mut bindings = Vec::new();
    let mut paths = Paths::default();
    for item in &file.items {
        paths.test = false;
        let declaration: Option<(&Ident, &str)> = match item {
            Item::Struct(x) => Some((&x.ident, "struct")),
            Item::Enum(x) => Some((&x.ident, "enum")),
            Item::Trait(x) => Some((&x.ident, "trait")),
            Item::Type(x) => Some((&x.ident, "type")),
            Item::Const(x) => Some((&x.ident, "const")),
            Item::Fn(x) => {
                paths.test = x
                    .attrs
                    .iter()
                    .any(|a| a.path().segments.last().is_some_and(|s| s.ident == "test"));
                Some((&x.sig.ident, "fn"))
            }
            Item::Use(x) if x.leading_colon.is_none() => {
                imports(&x.tree, &[], &mut bindings);
                None
            }
            _ => None,
        };
        if let Some((ident, kind)) = declaration {
            decls.push(json!([
                ident.to_string(),
                kind,
                ident.span().byte_range().start
            ]));
        }
        paths.visit_item(item);
    }
    Ok(json!({"declarations":decls, "imports":bindings, "uses":paths.uses}))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let source: String = serde_json::from_str(&line?)?;
        serde_json::to_writer(&mut stdout, &facts(&source).ok())?;
        writeln!(stdout)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_use_from_documentation_and_imports() {
        let code = "use crate::io::{Source as S, Sink}; // Sink\nimpl S for T {}";
        let result = facts(code).unwrap();
        assert_eq!(
            result["imports"][0],
            json!([["crate", "io"], "Source", "S"])
        );
        assert_eq!(
            result["uses"][0],
            json!([["S"], "trait_impl", code.find("S for")])
        );
        assert!(
            !result["uses"]
                .as_array()
                .unwrap()
                .iter()
                .any(|u| u[0][0] == "Sink")
        );
    }

    #[test]
    fn only_outer_scope_uses_are_observed() {
        let result =
            facts("mod tests { fn x() { Other::new(); } } #[test] fn t(){check();}").unwrap();
        assert_eq!(result["uses"].as_array().unwrap().len(), 1);
        assert_eq!(result["uses"][0][1], "test_path");
    }
}
