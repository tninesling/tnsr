//! Intern complete kernel bodies within one module. Only the entry name can vary.
use crate::{
    Function,
    codegen::{EntryBody, ModuleHeader},
};
use indexmap::IndexMap;
use std::collections::HashMap;
use std::sync::Arc;

const ENTRY_PREFIX: &str = ".visible .entry ";
const ENTRY_SUFFIX: &str = "\n\n";

/// Intern PTX in first-use order. Full string equality is required
/// on every hash hit.
#[derive(Default)]
pub struct KernelTable {
    bodies: IndexMap<String, Arc<str>>,
    minor: u8,
}

impl KernelTable {
    /// Render once so the caller can immediately recycle the instruction arena.
    pub fn intern(&mut self, function: &Function<'_>) -> Arc<str> {
        self.minor = self.minor.max(function.ptx_minor());
        self.bodies
            .entry(EntryBody(function).to_string())
            .or_insert_with(|| Arc::from(function.name))
            .clone()
    }

    pub fn unique_kernel_count(&self) -> usize {
        self.bodies.len()
    }

    fn entries_len(&self) -> usize {
        self.bodies
            .iter()
            .map(|(body, name)| ENTRY_PREFIX.len() + name.len() + body.len() + ENTRY_SUFFIX.len())
            .sum()
    }

    /// Count bytes for compilation metrics without copying the module again.
    pub fn module_source_len(&self, target: (u32, u32)) -> usize {
        ModuleHeader(target, self.minor).to_string().len() + self.entries_len()
    }

    pub fn module_source(&self, target: (u32, u32)) -> String {
        let mut source = ModuleHeader(target, self.minor).to_string();
        source.reserve(self.entries_len());
        for (body, name) in &self.bodies {
            source.push_str(ENTRY_PREFIX);
            source.push_str(name);
            source.push_str(body);
            source.push_str(ENTRY_SUFFIX);
        }
        source
    }
}

/// Maps repeated kernels to the first emitted entry with the same ABI and instructions.
#[derive(Default)]
pub struct KernelAliases(HashMap<String, String>);

impl KernelAliases {
    pub fn collect<'a, 'b: 'a>(functions: impl IntoIterator<Item = &'a Function<'b>>) -> Self {
        let mut table = KernelTable::default();
        let mut aliases = HashMap::new();
        for function in functions {
            let canonical = table.intern(function);
            if canonical.as_ref() != function.name {
                aliases.insert(function.name.to_owned(), canonical.to_string());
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
        let mut table = KernelTable::default();
        for function in &module.functions {
            table.intern(function);
        }
        assert_eq!(table.unique_kernel_count(), 3);
        let aliases = KernelAliases::collect(&module.functions);
        assert_eq!(aliases.canonical("alias"), "first");
        module.functions.retain(|f| !aliases.is_alias(f.name));
        let source = module.to_string();
        assert_eq!(table.module_source((8, 9)), source);
        assert!(source.contains(".target sm_89"));
        assert_eq!(source.matches(".visible .entry ").count(), 3);
        assert!(source.contains(".entry extra_arg("));
        assert!(source.contains(".entry other_body("));
        assert!(!source.contains(".entry alias("));
    }

    #[test]
    fn interned_entries_survive_arena_reuse_and_retargeting() {
        let mut table = KernelTable::default();
        let mut arena = Bump::new();
        for name in ["first", "alias"] {
            arena.reset();
            let mut function = Function::new(name, &arena);
            function.add_inst(Inst::Label("first"));
            function.add_inst(Inst::Ret);
            assert_eq!(table.intern(&function).as_ref(), "first");
        }
        drop(arena);
        for target in [(8, 9), (10, 0), (12, 0), (12, 1)] {
            let arena = Bump::new();
            let mut module = Module::new_with_target(target);
            let mut f = Function::new("first", &arena);
            f.add_inst(Inst::Label("first"));
            f.add_inst(Inst::Ret);
            module.add_function(f);
            assert_eq!(table.module_source(target), module.to_string());
            assert_eq!(table.module_source_len(target), module.to_string().len());
        }
    }
}
