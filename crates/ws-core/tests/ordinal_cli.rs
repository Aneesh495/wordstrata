use std::io::Write;
use std::path::{Path,PathBuf};
use std::process::{Command,Output,Stdio};

fn run(binary:&Path,args:&[&str],input:&str) -> Output {
    let mut child=Command::new(binary).args(args).stdin(Stdio::piped())
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn ordinal_study_actual_offline_entrypoint() {
    let root=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let temp=std::env::temp_dir().join(format!("wordstrata-ordinal-test-{}",std::process::id()));
    std::fs::create_dir_all(&temp).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
    let _cleanup=Cleanup(temp.clone());
    let binary=temp.join(format!("ordinal-study{}",std::env::consts::EXE_SUFFIX));
    let compile=Command::new("rustc").arg("--edition=2021").arg(root.join("studies/ordinal/main.rs"))
        .arg("-O").arg("-o").arg(&binary).output().unwrap();
    assert!(compile.status.success(),"{}",String::from_utf8_lossy(&compile.stderr));
    let sample="0 0\n0 1\n1 1\n2 2\n";
    let made=run(&binary,&["make","12"],sample);
    assert!(made.status.success(),"{}",String::from_utf8_lossy(&made.stderr));
    let cert=temp.join("study.txt");
    std::fs::write(&cert,&made.stdout).unwrap();
    let path=cert.to_str().unwrap();
    let checked=run(&binary,&["verify",path,"24"],sample);
    assert!(checked.status.success());
    assert_eq!(checked.stdout,b"VERIFIED\n");
    let unknown=run(&binary,&["verify",path,"23"],sample);
    assert!(!unknown.status.success());
    assert!(String::from_utf8_lossy(&unknown.stderr).contains("UNKNOWN requires 24"));
    assert!(!run(&binary,&["verify",path,"24"],"0 0\n0 1\n1 1\n2 0\n").status.success());
    let mut changed=String::from_utf8(made.stdout).unwrap();
    changed.push(' ');
    std::fs::write(&cert,changed).unwrap();
    assert!(!run(&binary,&["verify",path,"24"],sample).status.success());
    assert!(!run(&binary,&["make","11"],sample).status.success());
    assert!(!run(&binary,&["make","12"],"0 0 bad\n1 1\n").status.success());
}
