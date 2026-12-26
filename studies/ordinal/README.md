# Finite ordinal association study

This standalone mathematical study operates only on supplied synthetic integer
pairs, with two to nine rows for finite null distributions. It does not access
the historical corpus or alter the production inference API.

From a Rust 1.85+ checkout, without network access:

```sh
rustc --edition=2021 -O studies/ordinal/main.rs -o /tmp/ordinal-study
printf '0 0\n0 1\n1 1\n2 2\n' > /tmp/ordinal-rows.txt
/tmp/ordinal-study make 12 < /tmp/ordinal-rows.txt > /tmp/ordinal-certificate.txt
/tmp/ordinal-study verify /tmp/ordinal-certificate.txt 24 < /tmp/ordinal-rows.txt
```

The producer enumerates distinct second-axis assignments, weighted by label
multiplicity. The verifier enumerates every labelled permutation and checks the
source rows, pair-tally classification, exact signed squared tau-b, histogram,
and two-sided tail. Budget 23 cannot verify this example: 24 labelled
assignments are required. Invalid or unknown outcomes return nonzero and never
print VERIFIED. This is a finite mathematical distribution, not empirical
evidence about corpus relationships.

## Isolated source package

```sh
python3 studies/ordinal/package.py /tmp/ordinal-source.tar
mkdir -p /tmp/ordinal-source
tar -xf /tmp/ordinal-source.tar -C /tmp/ordinal-source
cd /tmp/ordinal-source
rustc --edition=2021 -O studies/ordinal/main.rs -o /tmp/ordinal-study
rustc --edition=2021 --test crates/ws-core/src/ordinal_study.rs -O -o /tmp/ordinal-tests
/tmp/ordinal-tests
```

The archive contains exactly five tracked source/license/documentation files.
Its canonical tar bytes use fixed metadata and can be rebuilt in a relocated
source directory. No corpus data, binaries, caches or network setup are required.
