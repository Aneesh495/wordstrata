//! Standalone exact study of ordinal association over synthetic integer pairs.
//! Not a replacement for the corpus statistical API.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PairTally {
    pub concordant: u64,
    pub discordant: u64,
    pub tie_x_only: u64,
    pub tie_y_only: u64,
    pub tie_both: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignedSquare {
    pub sign: i8,
    pub numerator: u64,
    pub denominator: u64,
}

fn choose_two(n: usize) -> u64 {
    let n = n as u64;
    n * n.saturating_sub(1) / 2
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl PairTally {
    /// Exact signed square of Kendall tau-b; undefined if either axis is constant.
    /// The tally must originate from an accepted study input (at most 4096 rows).
    pub fn tau_b_squared(self) -> Option<SignedSquare> {
        let c = self.concordant;
        let d = self.discordant;
        let n = c.checked_add(d)?;
        let denominator = n.checked_add(self.tie_x_only)?.checked_mul(n.checked_add(self.tie_y_only)?)?;
        if denominator == 0 {
            return None;
        }
        let numerator = c.abs_diff(d).checked_mul(c.abs_diff(d))?;
        let common = gcd(numerator, denominator);
        Some(SignedSquare {
            sign: if c > d { 1 } else if c < d { -1 } else { 0 },
            numerator: numerator / common,
            denominator: denominator / common,
        })
    }
}

fn prefix(tree: &[u64], mut end: usize) -> u64 {
    let mut out = 0;
    while end != 0 {
        out += tree[end];
        end &= end - 1;
    }
    out
}

fn add(tree: &mut [u64], mut index: usize) {
    while index < tree.len() {
        tree[index] += 1;
        index += index & index.wrapping_neg();
    }
}

/// Exact O(n log n) tally. Equal-x batches are queried before inserting any
/// member of the batch, so neither x ties nor double ties count as ordered pairs.
pub fn pair_tally(rows: &[(i64, i64)]) -> Option<PairTally> {
    if rows.len() > 4096 {
        return None;
    }
    let mut sorted = rows.to_vec();
    sorted.sort_unstable();
    let mut ys: Vec<_> = rows.iter().map(|p| p.1).collect();
    ys.sort_unstable();
    let y_ties = ys.chunk_by(|a,b| a == b).map(|g| choose_two(g.len())).sum::<u64>();
    ys.dedup();
    let mut tree = vec![0; ys.len()+1];
    let mut tally = PairTally::default();
    let mut seen = 0u64;
    for group in sorted.chunk_by(|a,b| a.0 == b.0) {
        let both: u64 = group.chunk_by(|a,b| a.1 == b.1).map(|g| choose_two(g.len())).sum();
        tally.tie_both += both;
        tally.tie_x_only += choose_two(group.len()) - both;
        for &(_, y) in group {
            let rank = ys.binary_search(&y).ok()? + 1;
            tally.concordant += prefix(&tree, rank-1);
            tally.discordant += seen - prefix(&tree, rank);
        }
        for &(_, y) in group {
            add(&mut tree, ys.binary_search(&y).ok()?+1);
        }
        seen += group.len() as u64;
    }
    tally.tie_y_only = y_ties - tally.tie_both;
    Some(tally)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering::{Equal, Less, Greater};

    pub(super) fn direct(rows: &[(i64,i64)]) -> PairTally {
        let mut t = PairTally::default();
        for i in 0..rows.len() {
            for j in i+1..rows.len() {
                match (rows[i].0.cmp(&rows[j].0), rows[i].1.cmp(&rows[j].1)) {
                    (Equal,Equal) => t.tie_both += 1,
                    (Equal,_) => t.tie_x_only += 1,
                    (_,Equal) => t.tie_y_only += 1,
                    (Less,Less) | (Greater,Greater) => t.concordant += 1,
                    _ => t.discordant += 1,
                }
            }
        }
        t
    }

    #[test]
    fn ordinal_tally_matches_all_6561_four_row_tie_patterns() {
        for code in 0..6561 {
            let mut v = code;
            let rows: Vec<_> = (0..4).map(|_| {
                let x = v%3-1; v/=3;
                let y = v%3-1; v/=3;
                (x,y)
            }).collect();
            let t = pair_tally(&rows).unwrap();
            assert_eq!(t,direct(&rows));
            assert_eq!(t.concordant+t.discordant+t.tie_x_only+t.tie_y_only+t.tie_both,6);
        }
    }

    #[test]
    fn ordinal_tau_b_exact_ties_extremes_and_bound() {
        let increasing = [(i64::MIN,-1),(0,0),(i64::MAX,1)];
        assert_eq!(pair_tally(&increasing).unwrap().tau_b_squared(),
            Some(SignedSquare { sign:1, numerator:1, denominator:1 }));
        let reverse = [(i64::MIN,1),(0,0),(i64::MAX,-1)];
        assert_eq!(pair_tally(&reverse).unwrap().tau_b_squared(),
            Some(SignedSquare { sign:-1, numerator:1, denominator:1 }));
        assert_eq!(pair_tally(&[(1,1),(1,2),(2,2)]).unwrap().tau_b_squared(),
            Some(SignedSquare { sign:1, numerator:1, denominator:4 }));
        assert_eq!(pair_tally(&[(1,1),(1,2)]).unwrap().tau_b_squared(),None);
        assert_eq!(pair_tally(&[]).unwrap(),PairTally::default());
        let large: Vec<_> = (0..4096).map(|i| (i/8, i%13)).collect();
        assert_eq!(pair_tally(&large).unwrap(),direct(&large));
        assert!(pair_tally(&vec![(0,0);4097]).is_none());
    }
}

/// Exact finite null distribution over labelled permutations of the second axis.
/// Repeated values are enumerated once per distinct assignment and weighted by
/// the multiplicity of permutations producing it, rather than mistaken for one
/// labelled permutation. No empirical or asymptotic inference is claimed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PermutationNull {
    pub observed_difference: i64,
    pub distinct_assignments: u64,
    pub labelled_assignments: u64,
    pub two_sided_tail: u64,
    pub histogram: Vec<(i64,u64)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NullOutcome {
    Complete(PermutationNull),
    Unknown { required_assignments: u64 },
    Invalid,
}

fn factorial(n: usize) -> u64 {
    (1..=n as u64).product()
}

fn difference(x: &[i64], y: &[i64]) -> i64 {
    use std::cmp::Ordering::Equal;
    let mut score = 0;
    for i in 0..x.len() {
        for j in i+1..x.len() {
            let a = x[i].cmp(&x[j]);
            let b = y[i].cmp(&y[j]);
            if a != Equal && b != Equal {
                score += if a == b { 1 } else { -1 };
            }
        }
    }
    score
}

pub fn permutation_null(rows: &[(i64,i64)], budget: u64) -> NullOutcome {
    use std::collections::BTreeMap;
    if !(2..=9).contains(&rows.len()) {
        return NullOutcome::Invalid;
    }
    let Some(observed) = pair_tally(rows) else { return NullOutcome::Invalid; };
    if observed.tau_b_squared().is_none() {
        return NullOutcome::Invalid;
    }
    let (x, mut y): (Vec<_>,Vec<_>) = rows.iter().copied().unzip();
    y.sort_unstable();
    let mut buckets: Vec<(i64,usize)> = y.chunk_by(|a,b| a==b).map(|g| (g[0],g.len())).collect();
    let multiplicity: u64 = buckets.iter().map(|(_,n)| factorial(*n)).product();
    let labelled = factorial(x.len());
    let required = labelled/multiplicity;
    if budget < required {
        return NullOutcome::Unknown { required_assignments: required };
    }
    fn visit(x: &[i64], values: &mut Vec<i64>, buckets: &mut [(i64,usize)],
             histogram: &mut BTreeMap<i64,u64>, multiplicity: u64) {
        if values.len()==x.len() {
            *histogram.entry(difference(x,values)).or_default() += multiplicity;
            return;
        }
        for i in 0..buckets.len() {
            if buckets[i].1!=0 {
                buckets[i].1-=1;
                values.push(buckets[i].0);
                visit(x,values,buckets,histogram,multiplicity);
                values.pop();
                buckets[i].1+=1;
            }
        }
    }
    let mut histogram = BTreeMap::new();
    visit(&x,&mut Vec::new(),&mut buckets,&mut histogram,multiplicity);
    let observed_difference = observed.concordant as i64-observed.discordant as i64;
    let two_sided_tail = histogram.iter().filter(|(score,_)| score.abs()>=observed_difference.abs())
        .map(|(_,mass)| *mass).sum();
    NullOutcome::Complete(PermutationNull {
        observed_difference, distinct_assignments: required, labelled_assignments: labelled,
        two_sided_tail, histogram: histogram.into_iter().collect(),
    })
}

#[cfg(test)]
mod null_tests {
    use super::*;
    use std::collections::BTreeMap;

    // Independent labelled index permutation enumeration and earlier direct
    // pair comparator. Equal values produce repeated labelled assignments.
    fn labelled_oracle(rows: &[(i64,i64)]) -> BTreeMap<i64,u64> {
        fn visit(rows: &[(i64,i64)], indices: &mut [usize], i: usize, out: &mut BTreeMap<i64,u64>) {
            if i == indices.len() {
                let paired: Vec<_> = rows.iter().zip(indices.iter()).map(|(p,j)| (p.0,rows[*j].1)).collect();
                let t = super::tests::direct(&paired);
                *out.entry(t.concordant as i64-t.discordant as i64).or_default() += 1;
                return;
            }
            for j in i..indices.len() {
                indices.swap(i,j);
                visit(rows,indices,i+1,out);
                indices.swap(i,j);
            }
        }
        let mut out=BTreeMap::new();
        visit(rows,&mut (0..rows.len()).collect::<Vec<_>>(),0,&mut out);
        out
    }

    #[test]
    fn ordinal_null_matches_independent_labelled_permutations() {
        for code in 0..729 {
            let mut v=code;
            let rows: Vec<_>=(0..3).map(|_| {
                let a=v%3;v/=3;
                let b=v%3;v/=3;
                (a,b)
            }).collect();
            let result=permutation_null(&rows,6);
            if pair_tally(&rows).unwrap().tau_b_squared().is_none() {
                assert_eq!(result,NullOutcome::Invalid);
            } else if let NullOutcome::Complete(null)=result {
                let expected=labelled_oracle(&rows);
                assert_eq!(null.histogram,expected.into_iter().collect::<Vec<_>>());
                assert_eq!(null.histogram.iter().map(|x|x.1).sum::<u64>(),6);
            } else { panic!("expected complete exact distribution"); }
        }
    }

    #[test]
    fn ordinal_null_tie_multiplicity_and_budget_are_exact() {
        let rows=[(0,0),(0,1),(1,1),(2,2)];
        assert_eq!(permutation_null(&rows,11),NullOutcome::Unknown{required_assignments:12});
        let NullOutcome::Complete(null)=permutation_null(&rows,12) else { panic!() };
        assert_eq!(null.labelled_assignments,24);
        assert_eq!(null.distinct_assignments,12);
        assert_eq!(null.histogram,labelled_oracle(&rows).into_iter().collect::<Vec<_>>());
        let ordered=[(0,0),(1,1),(2,2),(3,3)];
        let NullOutcome::Complete(extreme)=permutation_null(&ordered,24) else { panic!() };
        assert_eq!(extreme.two_sided_tail,2);
        assert_eq!(extreme.labelled_assignments,24);
        assert_eq!(permutation_null(&[(1,1),(1,2)],24),NullOutcome::Invalid);
        assert_eq!(permutation_null(&[(1,1);10],u64::MAX),NullOutcome::Invalid);
    }
}

/// Independent direct comparison of all unordered pairs, without sorting or
/// a Fenwick tree. Useful in detached verification of a mathematical tally.
pub fn verify_pair_tally(rows: &[(i64,i64)], claimed: PairTally) -> bool {
    use std::cmp::Ordering::{Equal, Less, Greater};
    if rows.len() > 4096 { return false; }
    let mut direct = PairTally::default();
    for i in 0..rows.len() {
        for j in i+1..rows.len() {
            match (rows[i].0.cmp(&rows[j].0),rows[i].1.cmp(&rows[j].1)) {
                (Equal,Equal) => direct.tie_both += 1,
                (Equal,_) => direct.tie_x_only += 1,
                (_,Equal) => direct.tie_y_only += 1,
                (Less,Less) | (Greater,Greater) => direct.concordant += 1,
                _ => direct.discordant += 1,
            }
        }
    }
    direct == claimed
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Replay {
    Verified,
    Rejected,
    Unknown { required_labelled_assignments: u64 },
}

/// Detached replay by literal labelled-index permutations, not the
/// producer's distinct-multiplicity recursion. Counts every label exactly.
pub fn verify_permutation_null(rows: &[(i64,i64)], claim: &PermutationNull, budget: u64) -> Replay {
    use std::collections::{BTreeMap,BTreeSet};
    if !(2..=9).contains(&rows.len()) { return Replay::Rejected; }
    if rows.iter().all(|p| p.0==rows[0].0) || rows.iter().all(|p| p.1==rows[0].1) {
        return Replay::Rejected;
    }
    let required = factorial(rows.len());
    if claim.labelled_assignments != required { return Replay::Rejected; }
    if budget < required { return Replay::Unknown { required_labelled_assignments:required }; }
    fn visit(rows: &[(i64,i64)], indices: &mut [usize], pos:usize,
             scores:&mut BTreeMap<i64,u64>, assignments:&mut BTreeSet<Vec<i64>>) {
        if pos==indices.len() {
            let y:Vec<_>=indices.iter().map(|i| rows[*i].1).collect();
            let mut score=0;
            for a in 0..rows.len() {
                for b in a+1..rows.len() {
                    let sign=|x:i64,z:i64| if x<z {-1} else if x>z {1} else {0};
                    score += sign(rows[a].0,rows[b].0)*sign(y[a],y[b]);
                }
            }
            *scores.entry(score).or_default()+=1;
            assignments.insert(y);
            return;
        }
        for i in pos..indices.len() {
            indices.swap(pos,i);
            visit(rows,indices,pos+1,scores,assignments);
            indices.swap(pos,i);
        }
    }
    let mut histogram=BTreeMap::new();
    let mut assignments=BTreeSet::new();
    visit(rows,&mut (0..rows.len()).collect::<Vec<_>>(),0,&mut histogram,&mut assignments);
    let observed=rows.iter().enumerate().map(|(i,a)| rows[i+1..].iter().map(|b| {
        let x=if a.0<b.0 {-1} else if a.0>b.0 {1} else {0};
        let y=if a.1<b.1 {-1} else if a.1>b.1 {1} else {0};
        x*y
    }).sum::<i64>()).sum::<i64>();
    let tail=histogram.iter().filter(|(k,_)| k.abs() >= observed.abs()).map(|(_,v)| *v).sum::<u64>();
    if claim.observed_difference==observed && claim.distinct_assignments==assignments.len() as u64 &&
       claim.two_sided_tail==tail && claim.histogram==histogram.into_iter().collect::<Vec<_>>() {
        Replay::Verified
    } else {
        Replay::Rejected
    }
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    #[test]
    fn ordinal_fixed_marginals_keep_tau_denominator_constant() {
        for code in 0..729 {
            let mut v=code;
            let rows: Vec<_>=(0..3).map(|_| {
                let a=v%3;v/=3;
                let b=v%3;v/=3;
                (a,b)
            }).collect();
            let denom=|x: PairTally| (x.concordant+x.discordant+x.tie_x_only)*
                                     (x.concordant+x.discordant+x.tie_y_only);
            let baseline=denom(pair_tally(&rows).unwrap());
            for order in [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]] {
                let permuted:Vec<_>=rows.iter().zip(order.iter()).map(|(p,i)| (p.0,rows[*i].1)).collect();
                assert_eq!(denom(pair_tally(&permuted).unwrap()),baseline);
            }
        }
    }

    #[test]
    fn ordinal_detached_replay_rejects_changed_mathematical_claims() {
        let rows=[(0,0),(0,1),(1,1),(2,2)];
        let t=pair_tally(&rows).unwrap();
        assert!(verify_pair_tally(&rows,t));
        let mut forged=t;
        forged.tie_both+=1;
        assert!(!verify_pair_tally(&rows,forged));
        let NullOutcome::Complete(w)=permutation_null(&rows,12) else { panic!() };
        assert_eq!(verify_permutation_null(&rows,&w,23),Replay::Unknown{required_labelled_assignments:24});
        assert_eq!(verify_permutation_null(&rows,&w,24),Replay::Verified);
        for field in 0..5 {
            let mut forged=w.clone();
            match field {
                0=>forged.labelled_assignments+=1,
                1=>forged.distinct_assignments+=1,
                2=>forged.observed_difference+=1,
                3=>forged.two_sided_tail+=1,
                _=>forged.histogram[0].1+=1,
            }
            assert_eq!(verify_permutation_null(&rows,&forged,24),Replay::Rejected);
        }
        assert_eq!(verify_permutation_null(&[(0,0),(0,1),(1,1),(2,0)],&w,24),Replay::Rejected);
    }
}

/** Canonical detached finite-study certificate. The bound is only for this
 * synthetic integer study, not the corpus or production interface. */
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct OrdinalCertificate {
    pub rows: Vec<(i64,i64)>,
    pub tally: PairTally,
    pub signed_square: SignedSquare,
    pub null: PermutationNull,
}

impl OrdinalCertificate {
    /// Complete only if the entire bounded null distribution was enumerated.
    pub fn build(rows:&[(i64,i64)], budget:u64) -> Option<Self> {
        let tally=pair_tally(rows)?;
        let signed_square=tally.tau_b_squared()?;
        let NullOutcome::Complete(null)=permutation_null(rows,budget) else { return None; };
        Some(Self { rows:rows.to_vec(),tally,signed_square,null })
    }

    /// Exact source comparison, direct pair tally and independent labelled replay.
    /// A budget shortfall is not verification.
    pub fn verify(&self, expected_rows:&[(i64,i64)], budget:u64) -> Replay {
        if self.rows!=expected_rows ||
           !verify_pair_tally(expected_rows,self.tally) ||
           self.tally.tau_b_squared()!=Some(self.signed_square) {
            return Replay::Rejected;
        }
        verify_permutation_null(expected_rows,&self.null,budget)
    }

    /// Single canonical representation with ascending histogram keys.
    pub fn encode(&self) -> String {
        use std::fmt::Write;
        let mut out=String::from("WORDSTRATA-ORDINAL 1\n");
        writeln!(&mut out,"rows {}",self.rows.len()).unwrap();
        for &(x,y) in &self.rows { writeln!(&mut out,"{x} {y}").unwrap(); }
        let t=self.tally;
        writeln!(&mut out,"tally {} {} {} {} {}",t.concordant,t.discordant,
                 t.tie_x_only,t.tie_y_only,t.tie_both).unwrap();
        let s=self.signed_square;
        writeln!(&mut out,"square {} {} {}",s.sign,s.numerator,s.denominator).unwrap();
        let n=&self.null;
        writeln!(&mut out,"null {} {} {} {}",n.observed_difference,n.distinct_assignments,
                 n.labelled_assignments,n.two_sided_tail).unwrap();
        writeln!(&mut out,"bins {}",n.histogram.len()).unwrap();
        for &(score,mass) in &n.histogram { writeln!(&mut out,"{score} {mass}").unwrap(); }
        out.push_str("end\n");
        out
    }

    /// Decode only bounded canonical syntax. This is not an acceptance
    /// certificate until independent verification succeeds.
    pub fn decode(text:&str) -> Option<Self> {
        if text.len()>8192 { return None; }
        let mut it=text.split_ascii_whitespace();
        fn take<T:std::str::FromStr>(it:&mut std::str::SplitAsciiWhitespace<'_>) -> Option<T> {
            it.next()?.parse().ok()
        }
        if it.next()?!="WORDSTRATA-ORDINAL" || it.next()?!="1" || it.next()?!="rows" { return None; }
        let count:usize=take(&mut it)?;
        if !(2..=9).contains(&count) { return None; }
        let mut rows=Vec::with_capacity(count);
        for _ in 0..count { rows.push((take(&mut it)?,take(&mut it)?)); }
        if it.next()?!="tally" { return None; }
        let tally=PairTally { concordant:take(&mut it)?,discordant:take(&mut it)?,
            tie_x_only:take(&mut it)?,tie_y_only:take(&mut it)?,tie_both:take(&mut it)? };
        if it.next()?!="square" { return None; }
        let signed_square=SignedSquare { sign:take(&mut it)?,numerator:take(&mut it)?,
                                            denominator:take(&mut it)? };
        if it.next()?!="null" { return None; }
        let observed_difference=take(&mut it)?;
        let distinct_assignments=take(&mut it)?;
        let labelled_assignments=take(&mut it)?;
        let two_sided_tail=take(&mut it)?;
        if it.next()?!="bins" { return None; }
        let bins:usize=take(&mut it)?;
        if !(1..=73).contains(&bins) { return None; }
        let mut histogram=Vec::with_capacity(bins);
        for _ in 0..bins {
            let score:i64=take(&mut it)?;
            let mass:u64=take(&mut it)?;
            if !(-36..=36).contains(&score) || mass==0 || mass>362880 ||
                histogram.last().is_some_and(|(prev,_)| *prev>=score) { return None; }
            histogram.push((score,mass));
        }
        if it.next()?!="end" || it.next().is_some() { return None; }
        let null=PermutationNull { observed_difference,distinct_assignments,
                                    labelled_assignments,two_sided_tail,histogram };
        let result=Self { rows,tally,signed_square,null };
        if result.encode()==text { Some(result) } else { None }
    }
}

#[cfg(test)]
mod certificate_tests {
    use super::*;
    #[test]
    fn ordinal_certificate_canonical_roundtrip_and_tamper() {
        let rows=[(0,0),(0,1),(1,1),(2,2)];
        let cert=OrdinalCertificate::build(&rows,12).unwrap();
        let text=cert.encode();
        let parsed=OrdinalCertificate::decode(&text).unwrap();
        assert_eq!(parsed,cert);
        assert_eq!(parsed.verify(&rows,23),Replay::Unknown{required_labelled_assignments:24});
        assert_eq!(parsed.verify(&rows,24),Replay::Verified);
        for malformed in [text.trim_end().to_string(),format!("{text}extra"),
            text.replace("rows 4","rows 04"),text.replace("rows 4","rows 999999999")] {
            assert!(OrdinalCertificate::decode(&malformed).is_none());
        }
        assert!(OrdinalCertificate::decode(&" ".repeat(8193)).is_none());
        assert!(OrdinalCertificate::build(&rows,11).is_none());
        for field in 0..7 {
            let mut edited=cert.clone();
            match field {
                0=>edited.rows[0].0=-1,
                1=>edited.tally.tie_x_only+=1,
                2=>edited.signed_square.numerator+=1,
                3=>edited.null.observed_difference+=1,
                4=>edited.null.distinct_assignments+=1,
                5=>edited.null.two_sided_tail+=1,
                _=>edited.null.histogram[0].1+=1,
            }
            let altered=OrdinalCertificate::decode(&edited.encode()).unwrap();
            assert_eq!(altered.verify(&rows,24),Replay::Rejected);
        }
    }

    #[test]
    fn ordinal_certificate_nine_rows_explicit_labelled_barrier() {
        let rows:Vec<_>=(0..9).map(|i| (i/2,i%3)).collect();
        let cert=OrdinalCertificate::build(&rows,1680).unwrap();
        let parsed=OrdinalCertificate::decode(&cert.encode()).unwrap();
        assert_eq!(parsed.null.distinct_assignments,1680);
        assert_eq!(parsed.null.labelled_assignments,362880);
        assert_eq!(parsed.null.observed_difference,7);
        assert_eq!(parsed.null.two_sided_tail,177120);
        assert_eq!(parsed.null.histogram.len(),43);
        assert_eq!(parsed.null.histogram.first(),Some(&(-26,432)));
        assert_eq!(parsed.null.histogram.last(),Some(&(26,432)));
        assert_eq!(parsed.null.histogram.iter().map(|p|p.1).sum::<u64>(),362880);
        assert_eq!(parsed.verify(&rows,362879),Replay::Unknown{required_labelled_assignments:362880});
        assert_eq!(parsed.verify(&rows,362880),Replay::Verified);
    }
}
