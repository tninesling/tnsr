//! Intern complete kernel bodies within one module. Only the entry name can vary.
use crate::Function;
use std::collections::HashMap;

/// Maps repeated kernels to the first emitted entry with the same ABI and instructions.
#[derive(Default)]
pub struct KernelAliases(HashMap<String, String>);

impl KernelAliases {
    pub fn collect<'a, 'b: 'a>(functions: impl IntoIterator<Item = &'a Function<'b>>) -> Self {
        let mut bodies = HashMap::new();
        let mut aliases = HashMap::new();
        for function in functions {
            let body = function.to_string().replacen(
                &format!(".entry {}", function.name),
                ".entry __tnsr_kernel",
                1,
            );
            let canonical = bodies.entry(body).or_insert(function.name);
            if *canonical != function.name {
                aliases.insert(function.name.to_owned(), (*canonical).to_owned());
            }
        }
        Self(aliases)
    }

    pub fn is_alias(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
    pub fn canonical<'a>(&'a self, name: &'a str) -> &'a str {
        self.0.get(name).map_or(name, String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Bump, Inst, Module};

    #[test]
    fn emitted_entries_share_only_equal_bodies_and_parameters() {
        let arena = Bump::new();
        let mut module = Module::new_with_target((8, 9));
        for name in ["first", "alias", "extra_arg", "other_body"] {
            let mut f = Function::new(name, &arena);
            f.add_param_u64("input");
            if name == "extra_arg" {
                f.add_param_u64("output");
            }
            if name == "other_body" {
                f.add_inst(Inst::Label("exit"));
            }
            f.add_inst(Inst::Ret);
            module.add_function(f);
        }
        let aliases = KernelAliases::collect(&module.functions);
        assert_eq!(aliases.canonical("alias"), "first");
        module.functions.retain(|f| !aliases.is_alias(f.name));
        let source = module.to_string();
        assert!(source.contains(".target sm_89"));
        assert_eq!(source.matches(".visible .entry ").count(), 3);
        assert!(source.contains(".entry extra_arg("));
        assert!(source.contains(".entry other_body("));
        assert!(!source.contains(".entry alias("));
    }
}
