# Releasing

A release is a tag on master. The tag runs `.github/workflows/release.yml`,
which checks the versions, builds the platform packages when their bytes
changed, and leaves a **draft** GitHub release. Nothing publishes itself:
the owner publishes the draft and edits the catalog entries by hand.

## Versions

| What | Where | Changes when |
|---|---|---|
| `version` | `torch/info.rkt`, and `version` in `flake.nix` | the Racket bindings change, so every release |
| the `cpu` natives' version | `native-version` in `torch/info.rkt`; the `#:version` of every `#:platform` dep in it; `version` in `pkgs/torch-x86_64-linux/info.rkt` and `pkgs/torch-aarch64-macosx/info.rkt` | their compiled bytes change: the shim, the libtorch pin or the build flags |
| the `cuda` natives' version | `version` in `pkgs/torch-cuda-x86_64-linux/info.rkt` | its compiled bytes, or the NVIDIA wheels it pins, change |
| the CUDA package's minimum `torch` | the `torch` dep in `pkgs/torch-cuda-x86_64-linux/info.rkt` | a release builds the `cuda` natives: it is that release's `version` |
| ABI stamp | `torch/foreign/raw/abi-stamp.rktd` (`nix run .#abi-stamp`) | a `cpp/include/torchrkt/c_api` header changes |
| natives' inputs | for each group, a sha256 of `git ls-tree -r HEAD` over its `inputs` in `scripts/release/release.rktd`, less its `inputs-exclude` paths | any tracked file its packages are built from changes |

The platform packages form two groups, each with one version: `cpu`
(`torch-x86_64-linux`, `torch-aarch64-macosx`) and `cuda`
(`torch-cuda-x86_64-linux`). A release builds a group or carries it: a carried
group uploads nothing, and its catalog entries keep pointing at the release
that built it.

Racket versions take no suffix, so a pre-release lives in the tag:
`v0.0.1-alpha` releases `version` 0.0.1. The workflow's `plan` job fails
unless:

- the tagged commit is on master, and the latest run of each status check
  master's rules require succeeded on it;
- the tag is `v<version>` or `v<version>-<suffix>`;
- `flake.nix`'s `version` equals `torch/info.rkt`'s;
- each platform dep's `#:version` and its `pkgs/*/info.rkt`'s `version` equal
  `native-version`, and the packages of any other group share one version;
- a `pkgs/*/info.rkt` that depends on `torch` asks for a `#:version` no newer
  than `torch/info.rkt`'s, and for exactly that one when this release builds
  its group (`raco` reads it as a minimum, so a carried package keeps its own);
- every package under `pkgs/` has one zip in one group of
  `scripts/release/release.rktd`, the `cpu` group's packages are those
  `torch/info.rkt` declares with `#:platform`, and each LGPL source named there
  is pinned in `scripts/platform/sources.txt`;
- `version` is no older than the previous release's, and equal to it only
  under a different tag (`v0.0.1-alpha`, then `v0.0.1`);
- for each group, the ABI stamp and the natives' inputs equal those the
  previous release's natives were built with, or its version has moved past
  theirs.

The previous release is the published release with a `manifest.json` whose
`version` is highest, the latest published among equals. A group whose version,
ABI stamp and inputs all match it is carried. Any change to a file the group is
built from, a shim source, a build script, a notice, needs a bump of that
group's version, or the run fails, naming the file to bump. The build scripts,
`cpp/` and `torch/LICENSE` belong to both groups. The inputs include the workflows that build
the natives. A file that only tests or audits the build belongs in
`inputs-exclude`; every pull request runs `release.rkt natives-inputs`, which
fails on an exclude that names no tracked file.

The CUDA build's libtorch and compiler are pinned in `flake.nix` and
`flake.lock`, which change for other reasons too, so
`scripts/platform/linux/cuda-inputs.txt` records their hashes and is the input.
When they disagree, `cuda-build-inputs`, and so `nix flake check`, fails at
evaluation and prints the lines to write.

## Tagging

`torch/info.rkt` and `flake.nix` carry the new `version`. When a group's
natives changed, its version moves too, and with the `cuda` group's the `torch`
dep in `pkgs/torch-cuda-x86_64-linux/info.rkt`:

```bash
git tag -a v0.0.1-alpha -m "torch 0.0.1-alpha"
git push origin v0.0.1-alpha
```

When the `cpu` natives build, the run calls `platform-linux.yml` and
`platform-macos.yml`, the same build, audit and install jobs CI runs, and the
MPS tests. When they don't, its `carried` jobs install the earlier release's
zips on Linux and macOS through a catalog that names them by their https URLs,
so a dead URL fails the run.

When the `cuda` natives build, the run calls `platform-linux-cuda-build.yml`,
then `platform-linux-cuda-install.yml`, which installs `torch`, the CPU package
(built or carried) and the CUDA package together on a runner without a GPU,
NVIDIA's 2.2 GB from PyPI included. When they don't, the same install runs on
the earlier release's zip, by its https URL and without NVIDIA's files, whose
pins `platform-linux-cuda.yml` checks weekly.

`scripts/release/fetch-carried.sh` downloads each carried zip. It must have the
sha256 in the previous `manifest.json` and the checksum in the previous
`catalog-entry.rktd`, and each LGPL source attached beside it must still answer.

The `assemble` job, with read-only permissions, builds the assets; the
`draft` job, the only one that can write, attests them, creates the draft
release (a pre-release when the tag has a suffix) and fails unless the
draft's asset names and sizes are the assembled ones. A draft for the tag
that exists already fails the run: delete the draft and re-run.

A `workflow_dispatch` run is a dry run. It takes an optional `tag` to check
as if pushed, builds and assembles everything, uploads the assets as the
`release-assets` artifact, and drafts nothing.

## The draft's assets

- `<package>.zip` and `<package>.zip.CHECKSUM` for each package of a group the
  release builds. The `.CHECKSUM` is the file `raco pkg` fetches beside a
  URL source and compares with the catalog's checksum.
- The source tarballs of the LGPL libraries the zips ship (libsndfile,
  mpg123, LAME), as pinned in `sources.txt`, once, when the release builds a
  group. LGPL-2.1 §4 asks for the source beside the object code.
- `catalog-entry.rktd`: a hash from package name to its catalog entry, in
  the catalog's own format. Platform packages point at
  `https://github.com/bkc39/rktorch/releases/download/<tag>/<package>.zip`
  for the tag that built them; `torch` at
  `https://github.com/bkc39/rktorch.git?path=torch#<tag>`.
- `manifest.json`: the tag, commit and `version`, and under `natives`, for each
  group, its `native-version`, `abi-stamp`, `natives-inputs`, the tag that built
  it (`natives-tag`), and each zip's and tarball's size and sha256
  (`platform-packages`, `sources`).
- `SHA256SUMS`, over every asset above.
- `provenance.sigstore.json`, the bundle of the build provenance attestation;
  `gh attestation verify <file> --repo bkc39/rktorch` checks any asset.

Every asset must be under 2 GiB, GitHub's limit, or the run fails.

## Publishing

In this order, so no user ever resolves a `torch` whose CPU natives aren't
published:

1. Read the draft: the notes, `manifest.json`, the run's install jobs.
   When it names a CUDA package, built or carried, the GPU gate below passes and
   its report is attached. Publish it.
2. When the release built the `cpu` natives, edit the entries of
   `torch-x86_64-linux` and `torch-aarch64-macosx` on pkgs.racket-lang.org to
   the sources in `catalog-entry.rktd`. Otherwise leave them.
3. Edit `torch`'s entry to `https://github.com/bkc39/rktorch.git?path=torch#<tag>`.
4. When the release built the `cuda` natives, edit `torch-cuda-x86_64-linux`'s
   entry, last: it asks for this `torch` version, and `raco` refuses to install
   it until `torch`'s entry has moved.

Make the edits of steps 3 and 4 back to back. Between them the catalog serves
the new `torch` with the old CUDA package, and if the ABI stamp moved, `torch`
raises on a machine with a usable GPU.

## The GPU gate

Every release with a CUDA package passes `scripts/release/gpu-gate.sh` before
its draft is published, whether the release builds that package or carries it:
`torch` is new either way. It runs by hand on the lab host, which has the GPU,
and is no CI job, since that host has thermal faults. At the tagged commit:

```bash
gh release download <tag> --repo bkc39/rktorch --dir .scratch/release   # a draft's too
scripts/release/gpu-gate.sh .scratch/release
gh release upload <tag> --repo bkc39/rktorch .scratch/gpu-gate/gpu-gate.md
```

A dry run's `release-assets` artifact serves as well as a draft's assets. The
script refuses a checkout that is not at the manifest's commit, and a zip
without the manifest's sha256; it fetches a carried zip from the release that
built it. Then, in an `ubuntu:24.04` container with Racket 9.1 and the GPU, it
installs `torch` and `torch-cuda-x86_64-linux` from a catalog of those zips,
with NVIDIA's 2.2 GB from PyPI, and checks that:

- the smoke passes;
- `(cuda-available?)` is `#t`, and the shim is the CUDA package's;
- a matmul, a convolution (cuDNN) and a linear solve (cuSOLVER) on `'cuda`
  equal the CPU's within 1e-4;
- every library `preload.rktd` lists is loaded from where the package's hook
  put it, those that no library in the zip names included, which the zip's
  audit cannot see (one missing from that list shows only if an operation here
  needs it);
- `04-mlp` trains on `'cuda` to the loss in [the epoch check's
  record](epoch-check.md#record), within its tolerance.

A second container, with the same installed packages and no GPU, checks that
`torch` loads the CPU package's shim, says so in one line on stderr and nothing
else, and trains `04-mlp`.

The script exits 0 only when every check passed. `gpu-gate.md`, in
`.scratch/gpu-gate/` or the directory given as a second argument, has each
check's value. That directory takes about 6.5 GB and can be deleted afterwards.

The containers get the GPU from `docker run --device` and read-only mounts of
the driver's libraries, which is what the NVIDIA container toolkit would
arrange, so the host needs only the driver, Docker, Racket, `git` and `curl`.

## After publishing

- `pkg-build.yml`, dispatched with `release_tag: <tag>`, checks out the tag
  and runs the package build server against a catalog whose
  `torch-x86_64-linux` is the https URL of the zip under the `cpu`
  `natives-tag` of the tag's `manifest.json`, before the next server build does the same.
- The package server's build, docs and test columns for `torch` are green,
  and the manual renders with its example chapters.
- `release-canary.yml`, dispatched: `raco pkg install torch` from
  pkgs.racket-lang.org on `ubuntu-latest` and `macos-26`, with Racket 9.1
  and stable, trains `04-mlp` and checks the package deps. It also runs
  weekly, to catch catalog drift and new Racket releases. Once a release is
  published, a catalog that doesn't have `torch` fails it.

## Rollback

Point the entries back in the reverse order: the CUDA package's, if this
release built it, `torch`'s to the previous tag, and, if this release built
them, the CPU and macOS packages', each to its source in the previous release's
`catalog-entry.rktd`. The first two are again back to back, for the same reason.
Never delete a published
release or asset: `raco pkg` re-downloads a package by its URL and checks its
checksum, so a deleted asset breaks every install that still resolves to it.
A draft can be deleted.

## Adding a platform package

1. Its skeleton under `pkgs/`. A CPU package is at `native-version` and has its
   `#:platform` deps in `torch/info.rkt` (and `platform-packages` in
   `torch/foreign/raw/native-location.rkt`, `own-platform-packages` in
   `nix/racket-deps/racket-deps.rkt`). A CUDA package has its group's version
   and depends on `torch`.
2. A line in the `zips` of its group in `scripts/release/release.rktd`: its
   zip's path under the directory the `assemble` job downloads every `torch-*`
   artifact into. The zip's file name is the package's name.
3. A job in `release.yml` calling the workflow that builds it, on its group's
   `<group>-build` output, one that installs what was built and one that
   installs a carried zip (the CPU packages share the `carried` matrix), all
   added to the `assemble` job's `needs` and its `if`. The reusable
   `*-build.yml` workflow joins the group's `inputs`; install jobs do not. A job
   that needs a job which may be skipped states `!cancelled()` or `always()`
   in its job-level `if`, or `failure()` when it runs only on a failure, and
   never `success()`, even beside `failure()`. A job without an `if` needs no
   two jobs skipped on different conditions, where a job whose `if` states
   `always()` counts as none. `raco test scripts/release` fails otherwise,
   since GitHub's `success()`, written or implicit, would skip it. Steps'
   `if`s are not checked.
