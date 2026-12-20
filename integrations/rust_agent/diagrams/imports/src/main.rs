//! Read a JSON string per line. Never compile or expand the supplied Rust.
use std::io::{self, BufRead};
use syn::{Item, UseTree};

fn roots(tree: &UseTree, out: &mut Vec<String>) {
    match tree {
        UseTree::Group(items) => {
            for item in &items.items {
                roots(item, out);
            }
        }
        UseTree::Path(p) => out.push(p.ident.to_string()),
        _ => {}
    }
}

fn declarations(tree: &UseTree, out: &mut Vec<String>) {
    match tree {
        UseTree::Group(items) => {
            for item in &items.items {
                declarations(item, out);
            }
        }
        UseTree::Path(p) if p.ident == "crate" => roots(&p.tree, out),
        _ => {}
    }
}

fn imports(text: &str) -> Option<Vec<(usize, usize, String)>> {
    let file = syn::parse_file(text).ok()?;
    let mut evidence = Vec::new();
    for item in file.items {
        if let Item::Use(u) = item {
            if u.leading_colon.is_some()
                || u.attrs
                    .iter()
                    .any(|a| a.path().is_ident("cfg") || a.path().is_ident("cfg_attr"))
            {
                continue;
            }
            let mut paths = Vec::new();
            declarations(&u.tree, &mut paths);
            let start = u.use_token.span.byte_range().start;
            let end = u.semi_token.span.byte_range().end;
            for name in paths {
                evidence.push((start, end, name));
            }
        }
    }
    Some(evidence)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let input: String = serde_json::from_str(&line?)?;
        println!("{}", serde_json::to_string(&imports(&input))?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_unicode_cfg_and_nested_scopes() {
        let src = "// π\nuse crate::{api::X, net::Y as Z, Item}; #[cfg(test)] use crate::foo::Q; mod nested {use crate::inner::Q;} use other::crate_name;";
        let rows = imports(src).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].2, "api");
        assert_eq!(rows[1].2, "net");
        assert_eq!(
            &src[rows[0].0..rows[0].1],
            "use crate::{api::X, net::Y as Z, Item};"
        );
        assert!(imports("use crate::").is_none());
    }
}
