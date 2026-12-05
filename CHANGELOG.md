# Changelog

Todas as mudanças notáveis deste projeto serão documentadas neste arquivo.

O formato segue aproximadamente [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/),
e o projeto adota [Versionamento Semântico](https://semver.org/lang/pt-BR/)
(enquanto estiver em `0.y.z`, mudanças que quebram compatibilidade podem
ocorrer em qualquer incremento de versão menor).

## [Unreleased]

Nada ainda.

## [0.2.1] — TUI Enhancement — 2026-12-04

Versão focada **exclusivamente** na interface de terminal — nenhuma
mudança na biblioteca (`src/tensor/`). Todos os gráficos usam dados
reais calculados pelo Tensor Engine; nenhuma funcionalidade de rede
neural é simulada.

### Added

- Interface com **múltiplas abas** (`Tabs`): "Tensor Explorer",
  "Charts", "Architecture Preview". Navegação com `←`/`→`, `h`/`l` ou
  `Tab`; saída com `q` ou `Esc`.
- **Tensor Explorer**: painel de informações (operações já existentes)
  + **heatmap** colorido (azul → vermelho) dos valores de `tensor_a`,
  célula por célula.
- **Charts**:
  - `BarChart` com os valores de `tensor_a` (barras escaladas x10 só
    para altura visual; o rótulo de cada barra mostra o valor real).
  - `Chart` (gráfico de linha) com os valores de `tensor_a` por índice
    e uma linha de referência horizontal na média.
  - `Sparkline` com a soma cumulativa de `tensor_a` (tendência).
- **Architecture Preview**: diagrama estático (ASCII) da arquitetura de
  rede neural planejada para v0.4.0, com banner de aviso claro de que é
  **apenas um preview visual, não funcional** — nada é calculado ali.

### Changed

- `Cargo.toml`: versão `0.2.0` → `0.2.1`.
- `src/bin/tui.rs`: reescrito por completo (única mudança de código
  desta versão).

### Known limitations (escopo, não bugs)

- O `BarChart` usa valores escalados para inteiro (ratatui exige
  `u64` para altura de barra); o valor real é mostrado como rótulo de
  texto em cada barra, não há perda de informação para o usuário.
- A aba "Architecture Preview" é deliberadamente estática/ilustrativa —
  não há rede neural real até v0.4.0.

## [0.2.0] — Foundation — 2026-12-04

### Added

- **Reorganização interna do Tensor Engine**: `tensor/mod.rs` dividido em
  `base.rs` (struct, erros, criação, indexação, reshape), `ops.rs`
  (operações matemáticas, já existente), `reductions.rs` (novo) e
  `shape_ops.rs` (novo). O módulo raiz agora só declara submódulos e
  reexporta a API pública.
- **Reduções** (`src/tensor/reductions.rs`): `mean()`, `max()`, `min()` —
  reduções totais sobre todos os elementos do tensor.
- **Operações de shape** (`src/tensor/shape_ops.rs`):
  - `transpose()`: transposição de tensores 2D.
  - `slice(dim, start, end)`: fatiamento ao longo de uma dimensão, para
    tensores de qualquer rank.
- Novas variantes de `TensorError`: `EmptyReduction`,
  `TransposeRankError`, `SliceDimOutOfRange`, `SliceRangeInvalid`.
- **TUI** atualizada para demonstrar as novas operações (reduções,
  transpose, slice), com destaque visual (amarelo) para o que é novo
  nesta versão.
- 15 novos testes automatizados (11 unitários + 3 de integração, mais a
  reorganização dos testes existentes por módulo).

### Changed

- `Cargo.toml`: versão `0.1.0` → `0.2.0`.

### Known limitations (escopo, não bugs)

- `transpose` só suporta tensores 2D (sem permutação de eixos arbitrária
  em N-D).
- `slice` sempre retorna uma cópia (não há views/zero-copy ainda).
- Ainda sem broadcasting, Autograd ou redes neurais (ver ROADMAP.md).

## [0.1.0] — Prototype — 2026-12-04

Primeira implementação funcional do framework. Escopo mínimo, mas real:
sem autograd, sem redes neurais, sem broadcasting — isso é proposital e
está planejado para versões futuras (ver ROADMAP.md).

### Added

- Estrutura inicial do projeto: crate único `tensorust` (biblioteca +
  binário `tensorust-tui`).
- **Tensor Engine básico** (`src/tensor/mod.rs`):
  - Struct `Tensor` com armazenamento denso row-major (`Vec<f64>`) e
    `shape`/`strides`.
  - Criação: `Tensor::from_vec`, `Tensor::zeros`, `Tensor::ones`,
    `Tensor::scalar`.
  - Indexação multidimensional: `get`/`set`, com erros tipados
    (`TensorError`).
  - `reshape` com validação de número de elementos.
  - Metadados: `shape()`, `ndim()`, `size()`, `data()`.
  - `Display` para depuração.
- **Operações matemáticas fundamentais** (`src/tensor/ops.rs`):
  - Elementwise: `add`, `sub`, `mul`, `div` (exigem mesmo shape).
  - Escalares: `add_scalar`, `sub_scalar`, `mul_scalar`, `div_scalar`.
  - `negate` (negação unária) e `sum` (redução total).
  - `matmul`: multiplicação de matrizes para tensores 2D.
  - Operadores idiomáticos `+`, `-`, `*`, `/`, `-` (unário) sobre `&Tensor`.
- **Interface Ratatui inicial** (`src/bin/tui.rs`):
  - Binário `tensorust-tui`, interface de terminal real (raw mode +
    alternate screen) que demonstra a criação de tensores e as
    operações de soma e `matmul`.
  - Encerramento limpo do terminal com a tecla `q`.
- Documentação: `README.md`, `CHANGELOG.md`, `ROADMAP.md`.
- 28 testes automatizados (22 testes unitários + 6 testes de integração),
  todos passando.

### Known limitations (escopo, não bugs)

- Sem broadcasting entre shapes diferentes.
- Sem Autograd / grafo computacional.
- Sem camadas de rede neural ou treinamento.
- `matmul` suporta apenas tensores 2D (sem batch de matrizes).
- TUI é uma demonstração estática do Tensor Engine, sem monitoramento de
  treinamento em tempo real (isso chega em versões futuras).

[Unreleased]: #
[0.2.1]: #
[0.2.0]: #
[0.1.0]: #
