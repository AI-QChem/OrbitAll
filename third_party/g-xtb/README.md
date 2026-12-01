# Vendored g-xTB binary

This directory contains a Linux x86_64 build of `xtb` with g-xTB compiled in,
downloaded verbatim from the upstream release:

- Source:    https://github.com/grimme-lab/g-xtb (commit on `main` as of 2026-05-22)
- File:      `xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz`
- SHA256:    see the `.sha256` sidecar file
- License:   GPL-3.0 (see `LICENSE`; upstream https://github.com/grimme-lab/g-xtb)

The Dockerfile extracts this tarball into `/opt/g-xtb` and adds
`/opt/g-xtb/xtb-6.7.1/bin` to `PATH`. The orbitall code (`gxtb.py`) defaults to
that same path so the `GxTBInterface` works without arguments inside the
container.

To refresh: re-download from upstream, verify the sidecar SHA256, and update
`UPSTREAM_README.md` if upstream notes change.
