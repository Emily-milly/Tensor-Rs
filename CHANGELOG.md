# Changelog

Todas as mudanças notáveis deste projeto serão documentadas neste arquivo.

O formato segue aproximadamente [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/),
e o projeto adota [Versionamento Semântico](https://semver.org/lang/pt-BR/)
(enquanto estiver em `0.y.z`, mudanças que quebram compatibilidade podem
ocorrer em qualquer incremento de versão menor).

## [Unreleased]

Nada ainda.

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
[0.1.0]: #
