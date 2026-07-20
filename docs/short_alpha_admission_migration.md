# Short Alpha Admission migration

The short-cycle strategy admission, review, paper-trading, and activation
system was extracted from this repository on 2026-07-20.

- New repository: https://github.com/yuping322/short-alpha-admission
- qsearch split baseline: `short-alpha-admission-split-base-20260720`
- Source path removed from qsearch: `short_alpha_admission_system/`

qsearch now owns factor search, factor research, and publication of
versioned factor releases only.  It must not import the admission package or
write admission runs.  The admission project consumes explicit market-data
and factor-release artifacts through its own configuration.
