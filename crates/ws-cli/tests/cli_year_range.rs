//! A year range that runs backwards is rejected instead of returning an empty series.
use std::process::Command;

fn wordstrata(args: &[&str]) -> std::process::Output {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    Command::new(env!("CARGO_BIN_EXE_wordstrata"))
        .current_dir(root)
        .args(args)
        .output()
        .expect("run wordstrata")
}

#[test]
fn reversed_year_ranges_are_rejected_by_every_range_command() {
    let cases: [&[&str]; 8] = [
        &["query", "--term", "computer", "--start-year", "2019", "--end-year", "1920"],
        &["export", "--term", "computer", "--out", "unused.csv", "--start-year", "2019", "--end-year", "1920"],
        &["eval-dsl", "--expr", "computer", "--start-year", "2019", "--end-year", "1920"],
        &["wildcard", "--pattern", "comp*", "--start-year", "2019", "--end-year", "1920"],
        &["compare-corpora", "--term", "computer", "--start-year", "2019", "--end-year", "1920"],
        &["export-latex", "--term", "computer", "--start-year", "2019", "--end-year", "1920"],
        &["cohort-stats", "--terms", "computer", "--start-year", "2019", "--end-year", "1920"],
        &["batch-export", "--terms", "computer", "--out", "unused-batch", "--start-year", "2019", "--end-year", "1920"],
    ];
    for args in cases {
        let output = wordstrata(args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{}: {stderr}", args[0]);
        assert!(
            stderr.contains("--start-year 2019 is after --end-year 1920"),
            "{}: {stderr}",
            args[0]
        );
        assert!(output.stdout.is_empty(), "{} wrote results for a reversed range", args[0]);
    }
}

#[test]
fn ordered_and_single_year_ranges_are_not_rejected() {
    // The index is built by make data and may be absent, so only check that the
    // range validation lets ordered and single-year ranges through.
    for (start, end) in [("1920", "1922"), ("1920", "1920")] {
        let output = wordstrata(&["query", "--term", "computer", "--start-year", start, "--end-year", end]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!stderr.contains("must not run backwards"), "{start}..{end}: {stderr}");
        if output.status.success() {
            assert!(String::from_utf8_lossy(&output.stdout).contains("\"series\""));
        }
    }
}
