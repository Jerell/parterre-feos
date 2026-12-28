# parterre-feos

[FeOs](https://github.com/feos-org/feos) 0.10.1 PC-SAFT compiled to WebAssembly for Parterre's second mixture thermodynamic provider (Parterre ADR-0041).

The crate exposes a `Mixture` built from FeOs parameter records (JSON), with:

- a PT flash (one, two, or three phases; the three-phase step is a successive-substitution solve built on FeOs stability analysis),
- a PH flash (single-phase solve, then FeOs `ph_flash`, then a temperature bracket over complete TP flashes; a target inside a jump in h(T) is rejected),
- stability analysis.

For a binary feed, a phase that destabilizes an initial split can provide a missing liquid starting point. The solver retries pairs that bracket the feed. A replacement pair must lower the feed Gibbs energy, conserve both components, match fugacities and pass stability checks on both endpoints.

Near binary coalescence, an empty stability search can miss a lower tangent plane. When the Gibbs curvature at constant temperature and pressure falls below half the ideal mixing curvature, check both directions from the phase composition. The search starts at half the minor fraction and takes 18 samples per direction, reducing the spacing by √2. A change in slope can bracket a minimum between samples. For a pair, use the line through the two Gibbs values to keep small fugacity residuals from shifting the reference.

A dimensionless tangent-plane distance below −10⁻¹⁰ after allowing for pressure error exposes an instability. A binary feed must resolve it with a verified split or return an error. A nonpositive curvature with no recovered candidate also prevents a stability claim. This bounded search cannot certify global stability.

At binary three-phase coexistence the feed, pressure and temperature can admit different phase fractions. If the retry verifies two different pairs, the flash refuses to choose between them. It also checks for this ambiguity when the initial search returns three candidates.

If a multicomponent feed has one unstable direction and the phase search leaves an unstable pair, a tighter solve from the feed can refine both endpoints. The refined pair must match the original phases, lower Gibbs energy and pass balance, fugacity and stability checks.

The PT feed stability retry permits 512 iterations. An empty or ambiguous retry cannot certify a split. Endpoint checks retain the default limit.

If the homogeneous PH stability analysis reaches both its initial limit and the 256-iteration retry limit, the solver probes two separate intervals where the temperature range permits. Each starts 5 K from the failed temperature and extends 2.5 K toward the target enthalpy. Exactly one interval must return a solution. Every trial in that interval must resolve two stable phases, and the enthalpy must stay within the current bounds.

Results are JSON in SI units. Parterre pins the release assets by SHA-256 and supplies its own parameter subset.

## Build

```sh
cargo build --lib --release --target wasm32-unknown-unknown
wasm-pack build --target nodejs --release --no-pack --out-dir pkg
```

Toolchain: Rust 1.95.0 (`rust-toolchain.toml`), wasm-bindgen 0.2.128, wasm-pack 0.13.1. Building with cargo first keeps host build scripts native when wasm-pack runs under Rosetta.

## Licence

MIT OR Apache-2.0, like FeOs. `LICENSE-MIT` and `LICENSE-APACHE` are the FeOs licence texts.
