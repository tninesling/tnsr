//! Fixed benchmark fixture. Each input line holds two whitespace-separated
//! maps of timing_ns values, separated by a tab. A line is a pair of runs.
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Write};

fn parse(text: &str) -> Result<BTreeMap<&str, u64>, &'static str> {
    let mut values = BTreeMap::new();
    for item in text.split_ascii_whitespace() {
        let (name, value) = item.split_once('=').ok_or("missing timing")?;
        if values
            .insert(name, value.parse().map_err(|_| "invalid ns")?)
            .is_some()
        {
            return Err("duplicate benchmark");
        }
    }
    Ok(values)
}

fn compare(old: Option<u64>, new: Option<u64>, threshold: Option<u32>) -> &'static str {
    match (old, new) {
        (None, _) => "added",
        (_, None) => "removed",
        (Some(0), _) => "undefined",
        (Some(before), Some(after)) => {
            if threshold.is_some_and(|limit| {
                u128::from(after) * 100 > u128::from(before) * (100 + u128::from(limit))
            }) {
                "regression"
            } else {
                "paired"
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let threshold = std::env::args()
        .nth(1)
        .map(|v| v.parse::<u32>())
        .transpose()?;
    if !cfg!(thresholds) && threshold.is_some() {
        return Err("thresholds require v2".into());
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (run, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let (old, new) = line.split_once('\t').ok_or("missing run")?;
        let old = parse(old)?;
        let new = parse(new)?;
        for name in old.keys().chain(new.keys()).collect::<BTreeSet<_>>() {
            let a = old.get(name).copied();
            let b = new.get(name).copied();
            let label = compare(a, b, threshold);
            let timing =
                |value: Option<u64>| value.map_or_else(|| "-".to_owned(), |v| v.to_string());
            writeln!(out, "{run} {name} {} {} {label}", timing(a), timing(b))?;
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_and_missing_values() {
        assert_eq!(compare(Some(100), Some(105), Some(5)), "paired");
        assert_eq!(compare(Some(100), Some(106), Some(5)), "regression");
        assert_eq!(compare(Some(100), Some(106), None), "paired");
        assert_eq!(compare(Some(0), Some(106), Some(5)), "undefined");
        assert_eq!(compare(None, Some(0), Some(5)), "added");
        assert_eq!(compare(Some(0), None, Some(5)), "removed");
        assert!(parse("bench=1 bench=2").is_err());
    }
}
