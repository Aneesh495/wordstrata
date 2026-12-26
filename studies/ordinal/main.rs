//! Standalone synthetic integer ordinal study. No corpus access.
#[path = "../../crates/ws-core/src/ordinal_study.rs"]
mod ordinal_study;
use ordinal_study::{OrdinalCertificate,Replay};
use std::io::{self, Read};

fn read_bounded(reader:impl Read) -> Result<String,String> {
    let mut bytes=Vec::new();
    reader.take(8193).read_to_end(&mut bytes).map_err(|e|e.to_string())?;
    if bytes.len()>8192 { return Err("study input exceeds 8192 bytes".into()); }
    String::from_utf8(bytes).map_err(|_|"expected UTF-8 study input".into())
}

fn rows(text:&str) -> Result<Vec<(i64,i64)>,String> {
    let mut out=Vec::new();
    for line in text.lines() {
        if out.len()==9 {return Err("study supports 2..9 rows".into());}
        let mut fields=line.split_ascii_whitespace();
        let parse=|s:Option<&str>| s.and_then(|v|v.parse::<i64>().ok()).ok_or_else(||"expected two signed integers per row".to_string());
        let x=parse(fields.next())?;
        let y=parse(fields.next())?;
        if fields.next().is_some() {return Err("expected exactly two fields".into());}
        out.push((x,y));
    }
    if out.len()<2 {return Err("study supports 2..9 rows".into());}
    Ok(out)
}

fn run() -> Result<(),String> {
    let args:Vec<String>=std::env::args().skip(1).collect();
    let usage="usage: ordinal-study make BUDGET < rows.txt | ordinal-study verify CERTIFICATE BUDGET < rows.txt";
    let (mode,path,budget)=match args.as_slice() {
        [mode,budget] if mode=="make" => (mode.as_str(),None,budget),
        [mode,path,budget] if mode=="verify" => (mode.as_str(),Some(path),budget),
        _ => return Err(usage.into()),
    };
    let budget=budget.parse::<u64>().map_err(|_|"invalid enumeration budget".to_string())?;
    let source=rows(&read_bounded(io::stdin().lock())?)?;
    if mode=="make" {
        let certificate=OrdinalCertificate::build(&source,budget)
            .ok_or_else(||"invalid study or insufficient distinct-assignment budget".to_string())?;
        print!("{}",certificate.encode());
        return Ok(());
    }
    let file=std::fs::File::open(path.ok_or(usage)?).map_err(|e|e.to_string())?;
    let cert=OrdinalCertificate::decode(&read_bounded(file)?).ok_or("invalid canonical certificate")?;
    match cert.verify(&source,budget) {
        Replay::Verified => {println!("VERIFIED");Ok(())}
        Replay::Rejected => Err("REJECTED".into()),
        Replay::Unknown { required_labelled_assignments } =>
            Err(format!("UNKNOWN requires {required_labelled_assignments} labelled assignments")),
    }
}

fn main() {
    if let Err(error)=run() {eprintln!("{error}");std::process::exit(1);}
}
