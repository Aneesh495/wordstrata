//! A missing index directory or lexicon is reported with the path that was looked up.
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
fn missing_index_directory_is_named_by_query_and_export() {
    let missing = std::env::temp_dir().join(format!("ws_missing_index_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&missing);
    let missing_arg = missing.to_str().unwrap().to_string();
    let out = missing.join("out.csv");
    let out_arg = out.to_str().unwrap().to_string();

    for args in [
        vec!["query", "--term", "computer", "--index-dir", missing_arg.as_str()],
        vec!["export", "--term", "computer", "--index-dir", missing_arg.as_str(), "--out", out_arg.as_str()],
    ] {
        let output = wordstrata(&args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{}: {stderr}", args[0]);
        assert!(
            stderr.contains(&format!("index directory missing: {missing_arg}")),
            "{}: {stderr}",
            args[0]
        );
    }
    assert!(!out.exists(), "export wrote output for a missing index");
}

#[test]
fn index_directory_without_a_lexicon_names_the_lexicon_path() {
    let empty = std::env::temp_dir().join(format!("ws_empty_index_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&empty);
    std::fs::create_dir_all(&empty).unwrap();
    let empty_arg = empty.to_str().unwrap().to_string();

    let output = wordstrata(&["query", "--term", "computer", "--index-dir", &empty_arg]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains(&format!("lexicon missing: {}", empty.join("lexicon.wslx").display())),
        "{stderr}"
    );
    let _ = std::fs::remove_dir_all(&empty);
}
