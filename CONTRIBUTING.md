# Contributing

Use the [installation guide](docs/getting-started/README.md) and run
`python3 scripts/check_release.py` before submitting changes. This offline gate
checks public documentation, bundled evidence, figures and Python tooling.
For build-path changes also build the affected component from a fresh checkout.
Run GPU measurements only on a device you can use, with explicit configuration.

Keep generated builds, environments, large inputs and local results out of
commits. Original measurement records are immutable; add a new campaign and
record its provenance instead of editing old measurements. New figure inputs
and minimal test fixtures should be explicitly added and hashed in the data
manifest when applicable. Keep installation instructions and the public overview in English.

Preserve upstream source notices and document changes to vendored code. See
[license scope](LICENSE.md) before contributing or redistributing.
For collaboration, questions and suggested changes: gju06051@gmail.com.
