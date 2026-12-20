//! Parse the submitted text only. This program never expands a macro or runs project code.
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{Attribute, Block, ImplItem, Item, Signature, TraitItem, Visibility};

fn slice<'a>(src: &'a str, item: &impl Spanned) -> &'a str {
    &src[item.span().byte_range()]
}

fn excluded(src: &str, attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| {
        let name = slice(src, a.path());
        name.contains("test")
            || name == "bench"
            || name == "ignore"
            || (name.starts_with("cfg") && slice(src, a).contains("test"))
    })
}

#[derive(Default)]
struct Calls(Vec<String>);

impl<'ast> Visit<'ast> for Calls {
    fn visit_expr_method_call(&mut self, e: &'ast syn::ExprMethodCall) {
        self.0.push(e.method.to_string());
        visit::visit_expr_method_call(self, e);
    }
    fn visit_expr_call(&mut self, e: &'ast syn::ExprCall) {
        if let syn::Expr::Path(expr) = e.func.as_ref() {
            if let Some(last) = expr.path.segments.last() {
                self.0.push(last.ident.to_string());
            }
        }
        visit::visit_expr_call(self, e);
    }
}

struct Collector<'a> {
    source: &'a str,
    rows: Vec<Value>,
}

impl Collector<'_> {
    fn collect(
        &mut self,
        attrs: &[Attribute],
        vis: &Visibility,
        sig: &Signature,
        body: &Block,
        owner: &str,
    ) {
        if excluded(self.source, attrs) || sig.unsafety.is_some() || body.stmts.is_empty() {
            return;
        }
        let docs: Vec<_> = attrs
            .iter()
            .filter_map(|attr| {
                if attr.path().is_ident("doc") {
                    if let syn::Meta::NameValue(nv) = &attr.meta {
                        if let syn::Expr::Lit(literal) = &nv.value {
                            if let syn::Lit::Str(s) = &literal.lit {
                                return Some(s.value());
                            }
                        }
                    }
                }
                None
            })
            .collect();
        let start = match vis {
            Visibility::Inherited => sig.span().byte_range().start,
            _ => vis.span().byte_range().start,
        };
        let open = body.brace_token.span.open().byte_range().start;
        let close = body.brace_token.span.close().byte_range().start;
        let mut calls = Calls::default();
        calls.visit_block(body);
        let signature = self.source[start..open].trim();
        let answer = self.source[open + 1..close].trim();
        if syn::parse_str::<syn::ItemFn>(&format!("{signature} {{\n{answer}\n}}")).is_err() {
            return;
        }
        self.rows.push(
            json!({"start":start, "open":open, "close":close, "owner":owner,
           "name":sig.ident.to_string(), "docs":docs.join("\n"), "calls":calls.0,
           "attr_start":attrs.first().map_or(start, |a| a.span().byte_range().start)}),
        );
    }

    fn items(&mut self, items: &[Item]) {
        for item in items {
            match item {
                Item::Fn(f) => self.collect(&f.attrs, &f.vis, &f.sig, &f.block, ""),
                Item::Impl(i) if !excluded(self.source, &i.attrs) => {
                    let owner = slice(self.source, &*i.self_ty);
                    for item in &i.items {
                        if let ImplItem::Fn(f) = item {
                            self.collect(&f.attrs, &f.vis, &f.sig, &f.block, owner);
                        }
                    }
                }
                Item::Trait(t) if !excluded(self.source, &t.attrs) => {
                    for item in &t.items {
                        if let TraitItem::Fn(f) = item {
                            if let Some(block) = &f.default {
                                self.collect(
                                    &f.attrs,
                                    &Visibility::Inherited,
                                    &f.sig,
                                    block,
                                    &t.ident.to_string(),
                                );
                            }
                        }
                    }
                }
                Item::Mod(m)
                    if !excluded(self.source, &m.attrs)
                        && !m.ident.to_string().contains("test") =>
                {
                    if let Some((_, items)) = &m.content {
                        self.items(items);
                    }
                }
                _ => {}
            }
        }
    }
}

fn functions(source: &str) -> syn::Result<Vec<Value>> {
    let file = syn::parse_file(source)?;
    let mut collector = Collector {
        source,
        rows: Vec::new(),
    };
    collector.items(&file.items);
    Ok(collector.rows)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let text: String = serde_json::from_str(&line?)?;
        serde_json::to_writer(&mut out, &functions(&text).ok())?;
        writeln!(out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_offsets_and_ignores_test_code() -> syn::Result<()> {
        let src = "impl Data {\n /// π\n pub fn first(&self) -> u8 { self.0[0] } }\n #[cfg(test)] mod checks { fn helper() { unreachable!() } }";
        let rows = functions(src)?;
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row["owner"], "Data");
        assert_eq!(row["docs"], " π");
        let start = row["start"].as_u64().unwrap() as usize;
        let end = row["close"].as_u64().unwrap() as usize;
        assert_eq!(&src[start..=end], "pub fn first(&self) -> u8 { self.0[0] }");
        assert!(functions("fn bad() {").is_err());
        Ok(())
    }
}
