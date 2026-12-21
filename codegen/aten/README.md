# Vendored ATen schema (pinned)

`native_functions.yaml` and `tags.yaml` are vendored verbatim from the
pytorch **v2.16.0** tag — the newest C++ libtorch we link against
(`atenSchemaVersion` in `flake.nix`) — NOT from whatever python torch a
shell carries. macOS links 2.16.0; Linux still links 2.14.0, and the
bindings this schema generates for the allowlisted ops are the same as
2.14.0's apart from the version in their headers. Do not "refresh" these
from another torch; bump them only when the pinned libtorch itself is
bumped.

Source:

- https://raw.githubusercontent.com/pytorch/pytorch/v2.16.0/aten/src/ATen/native/native_functions.yaml
- https://raw.githubusercontent.com/pytorch/pytorch/v2.16.0/aten/src/ATen/native/tags.yaml

sha256 at vendoring time (2026-12-17):

```
1f1beb7d144f93e1c9b57d56f3489a7b8504f6be043cf1159a9522202ae50c07  native_functions.yaml
013f0f6de0b8503050999db8f68e82bc9f1b009d9955d54dd13e6a648ca2c5c0  tags.yaml
```

These files are parsed by `torchgen` via `torchgen.gen.parse_native_yaml`.
`nix run .#codegen` takes it from the v2.16.0 tag itself (`torchgenSource`
in `flake.nix`), because the torchgen of nixpkgs' python torch (2.12)
rejects this schema. CI's drift check runs that command. The dev shell's
`python3 -m codegen` still takes torchgen from the shell's python torch,
which on x86_64-linux is PyTorch's 2.14 wheel; that route has not been run
against this schema, so regenerate with `nix run .#codegen`.
