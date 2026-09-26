# parterre-feos

[FeOs](https://github.com/feos-org/feos) 0.10.1 PC-SAFT compiled to WebAssembly for Parterre's second mixture thermodynamic provider (Parterre ADR-0041).

The crate exposes a `Mixture` built from FeOs parameter records (JSON), with:

- a PT flash (one, two, or three phases; the three-phase step is a successive-substitution solve built on FeOs stability analysis),
- a PH flash (single-phase solve, then FeOs `ph_flash`, then a temperature bracket over complete TP flashes; a target inside a jump in h(T) is rejected),
- stability analysis.

Results are JSON in SI units. Parterre pins the release assets by SHA-256 and supplies its own parameter subset.

## Build

```sh
cargo build --lib --release --target wasm32-unknown-unknown
wasm-pack build --target nodejs --release --no-pack --out-dir pkg
```

Toolchain: Rust 1.95.0 (`rust-toolchain.toml`), wasm-bindgen 0.2.128, wasm-pack 0.13.1. Building with cargo first keeps host build scripts native when wasm-pack runs under Rosetta.

## Licence

MIT OR Apache-2.0, like FeOs. `LICENSE-MIT` and `LICENSE-APACHE` are the FeOs licence texts.
