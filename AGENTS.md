# AGENTS.md — dubsync (Termux CLI)

> **Precedência:** instruções explícitas do prompt atual do usuário sempre prevalecem sobre qualquer convenção deste arquivo.

## Ambiente e Build (Termux / Android arm64 — 100% CLI)

- **Branch ativa:** `menos-ram`.
- **Escopo estritamente CLI:** ambiente sem X11/Wayland e com RAM limitada. **Nunca** compile, teste ou trabalhe em GUI (`src/gui/` e `src/bin/dubsync_gui.rs` estão fora de escopo; só tocar se estritamente necessário para evitar quebra de struct).
- **Flags obrigatórias:** sempre use `--no-default-features` (a feature `default` ativa `gui`) e `-j 2` (controle de RAM e temperatura).
- **Checar (zero warnings):**
  ```bash
  cargo check --no-default-features --bin dubsync -j 2
  ```
- **Testes unitários:**
  ```bash
  cargo test --no-default-features --lib -j 2
  ```
- **Build release e instalação:**
  ```bash
  RUSTFLAGS="-C target-cpu=native" cargo build --release --no-default-features --bin dubsync -j 2
  cp target/release/dubsync /data/data/com.termux/files/usr/bin/dubsync && chmod +x /data/data/com.termux/files/usr/bin/dubsync
  ```
- **Limpeza:** remova arquivos temporários de testes E2E em `$TMPDIR` ao concluir.

## Arquitetura CLI (`src/`)

- `src/bin/dubsync.rs` — ponto de entrada CLI, validação de argumentos/faixas e chamada ao pipeline (`src/bin/dubsync_gui.rs` é apenas GUI).
- `src/cli.rs` — definições `clap`, `DubCodec`, modos de FPS/sincronia e `RunConfig`.
- `src/interactive.rs` — fluxo interativo no terminal quando flags obrigatórias não são passadas.
- `src/lib.rs` — orquestração do pipeline (`run_pipeline`): extração, correlação, sync, legendas e remux.
- `src/correlation/` — GCC-PHAT (`gcc_phat.rs`), correlação deslizante (`sliding.rs`), mapa global/híbrido (`global_map.rs`) e `OffsetMap` (`offset_map.rs`).
- `src/sync/` — `applier.rs`: corte/emenda em streaming (`InMasterSilence`, `InDubSilence`, `AtBoundary`), fill de Master e encode direto/Opus paralelo.
- `src/audio/` — I/O PCM/WAV em blocos (`wav.rs`), VAD/silêncios (`vad.rs`), picos (`peaks.rs`), stretch FPS (`stretch.rs`) e stitching Ogg/Opus (`ogg_opus.rs`).
- `src/ffmpeg.rs`, `src/ffprobe.rs`, `src/binpath.rs` — sondagem de streams, pipes de extração/encode/remux e resolução de binários externos.
- `src/subtitle/` — extração e remapeamento de legendas SRT via `OffsetMap`.
- `src/report.rs`, `src/progress.rs` — resumo no terminal (`RunSummary`/`StderrReporter`) e relatório detalhado (`--report` JSON/CSV/HTML).
- `src/tempdir.rs`, `src/error.rs` — workspace temporário e erros (`DubsyncError`).
- `src/gui/` — **não utilizado** (fora de escopo no Termux; depende da feature `gui`).

## Princípios Técnicos e Regressão

- **Baixa RAM / streaming:** preserve o processamento em blocos/pipes e evite carregar faixas de áudio inteiras na memória sem necessidade.
- **Precisão de corte e silêncio:** preserve a precisão do `OffsetMap`, detecção de silêncios e estratégias de emenda (`InMasterSilence`, `InDubSilence`, `AtBoundary`).
- **Separação dos 3 modos de sincronia** (salvo alteração explícita pedida pelo usuário):
  - **Padrão:** recap de abertura ativo + alinhamento estritamente monotônico.
  - **`--fill-extended-scenes`:** cenas extras internas + tail pós-EOF, mantendo alinhamento monotônico.
  - **`--reordered-scenes`:** busca global não-monotônica.
- **Saída e observabilidade:** mantenha o resumo no terminal limpo e preserve diagnósticos detalhados no `--report` JSON.
- **Testes obrigatórios:** toda mudança de comportamento, CLI ou relatório deve incluir/atualizar testes unitários e passar 100% da suíte (`cargo test --no-default-features --lib -j 2`) antes do commit.
