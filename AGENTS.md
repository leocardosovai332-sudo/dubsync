# Regras Obrigatórias — Termux ARM64

- Ambiente sem X11/Wayland e com RAM limitada.
- NUNCA rode `cargo build`, `cargo check` ou `cargo test` puros (a feature `gui` falhará).
- SEMPRE use `--no-default-features` e `-j 2`:
  - Checar: `cargo check --no-default-features --bin dubsync -j 2`
  - Testar: `cargo test --no-default-features --lib -j 2`
  - Build final: `cargo build --release --no-default-features --bin dubsync -j 2`
- Preserve 100% da precisão do `OffsetMap`, detecção de silêncios e estratégias de corte (`InMasterSilence`, `InDubSilence`, `AtBoundary`).
