# ROADMAP — tensorust

> Este documento substitui o esquema anterior de "Versão/Etapa" por um
> esquema de versionamento semântico (SemVer) profissional, de `v0.1.0`
> até `v1.0.0`, conforme decisão registrada em 2026-12-04.

Framework de deep learning em Rust, desenvolvido progressivamente em três
linhas de maturidade, cada uma com cinco versões.

## Versão atual
**v0.2.1 — TUI Enhancement** ✅ implementada, aguardando revisão/aprovação
para avançar para v0.3.0.

> Nota: `v0.2.1` não estava no plano original; foi inserida a pedido do
> usuário como uma versão intercalada, dedicada exclusivamente à
> interface Ratatui (sem mudanças na biblioteca). Segue o padrão SemVer
> de patch release (mudança sem quebra de compatibilidade e sem novas
> funcionalidades de biblioteca).

---

## Linha 1 — Versões iniciais

### v0.1.0 — Prototype ✅ CONCLUÍDA
- [x] Estrutura inicial do projeto (crate único: lib + bin `tensorust-tui`).
- [x] Tensor Engine básico (struct `Tensor`, criação, indexação, reshape).
- [x] Operações matemáticas fundamentais (elementwise, escalares, matmul 2D).
- [x] Interface Ratatui inicial (demo interativa do Tensor Engine).
- [x] 28 testes automatizados (22 unitários + 6 integração), todos passando.
- [x] README.md, CHANGELOG.md, ROADMAP.md.

### v0.2.0 — Foundation ✅ CONCLUÍDA
- [x] Melhor organização interna: `tensor/mod.rs` dividido em `base.rs`,
      `ops.rs`, `reductions.rs`, `shape_ops.rs`.
- [x] Expansão das operações de tensores: `mean`, `max`, `min`,
      `transpose` (2D), `slice` (N-D, uma dimensão por vez).
- [x] Testes automatizados formalizados e organizados por módulo (34
      unitários + 9 de integração = 43 testes, todos passando).
- [x] Melhorias na interface Ratatui (painel com reduções, transpose e
      slice, destacado visualmente).

### v0.2.1 — TUI Enhancement ✅ CONCLUÍDA (versão intercalada, fora do plano original)
- [x] Interface com múltiplas abas (Tensor Explorer, Charts, Architecture
      Preview), navegável por teclado.
- [x] Tensor Explorer: painel de informações + heatmap colorido dos
      valores de um tensor.
- [x] Charts: `BarChart`, `Chart` (linha, com referência de média) e
      `Sparkline`, todos com dados reais do Tensor Engine.
- [x] Architecture Preview: diagrama estático da rede neural planejada
      para v0.4.0, claramente marcado como preview não-funcional.
- [x] Nenhuma mudança na biblioteca (`src/tensor/`) — escopo 100% TUI.
- [x] 43/43 testes continuam passando (nenhum teste novo necessário,
      já que a lógica da biblioteca não mudou).

### v0.3.0 — Alpha ⏳ PRÓXIMA (aguardando autorização)
- [ ] Introdução do Autograd (rastreamento de operações, `requires_grad`).
- [ ] Computational Graph inicial (grafo de operações para backward).
- [ ] Primeiras funcionalidades de redes neurais (estrutura de camada
      genérica).

### v0.4.0 — Alpha 2
- [ ] Backpropagation funcional sobre o grafo computacional.
- [ ] Camadas Dense (totalmente conectadas).
- [ ] Funções de ativação (ReLU, Sigmoid, Tanh, etc.).
- [ ] Treinamento inicial (loop de treino simples, loss básica).

### v0.5.0 — Beta
- [ ] Integração dos módulos (Tensor + Autograd + NN + TUI).
- [ ] Treinamento funcional de ponta a ponta.
- [ ] Monitoramento de treinamento pela Ratatui (métricas em tempo real).
- [ ] Primeira versão utilizável do framework.

---

## Linha 2 — Versões intermediárias (v0.6.0 – v0.10.0)

Evolução progressiva e mensurável de: Tensor Engine, Autograd, Neural
Network Engine, Otimizadores, Datasets, Gerenciamento de memória,
Desempenho, Interface Ratatui. Cada versão desta linha trará
funcionalidades reais, melhorias mensuráveis (com benchmarks ou métricas
comparáveis) e testes.

- [ ] **v0.6.0** — a definir em detalhe quando iniciada (provável foco:
      broadcasting no Tensor Engine).
- [ ] **v0.7.0** — a definir (provável foco: Autograd mais completo /
      grafo computacional revisado).
- [ ] **v0.8.0** — a definir (provável foco: mais camadas, otimizadores).
- [ ] **v0.9.0** — a definir (provável foco: datasets, treinamento em
      batches, métricas).
- [ ] **v0.10.0** — a definir (provável foco: gerenciamento de memória e
      desempenho, consolidação da TUI intermediária).

> O detalhamento exato de cada versão desta linha será definido e
> apresentado para aprovação **antes** de cada versão começar a ser
> desenvolvida, assim como ocorreu com a Linha 1.

---

## Linha 3 — Versões avançadas (v0.11.0 – v1.0.0)

Objetivo: arquitetura consolidada, operações tensoriais avançadas,
Autograd robusto, treinamento mais sofisticado, paralelismo, backend
otimizado em Rust, serialização de modelos, interface TUI completa,
documentação técnica, testes de integração e benchmarks.

- [ ] v0.11.0 até v0.19.0 — a definir progressivamente.
- [ ] **v1.0.0** — versão estável e utilizável do framework (release).

---

## Testes realizados (acumulado)
- `cargo check`: ✅ OK (v0.2.1).
- `cargo test`: ✅ 43/43 testes passando (inalterado desde v0.2.0, pois
  v0.2.1 só mudou a TUI).
  - 34 testes unitários (`base`, `ops`, `reductions`, `shape_ops`).
  - 9 testes de integração (`tensor_tests.rs`, `tensor_ops_tests.rs`,
    `tensor_v0_2_tests.rs`).
- `cargo build --release` (lib + bin `tensorust-tui`): ✅ OK.

## Próximos objetivos
1. Aguardar sua revisão e aprovação da v0.2.1 (interface, changelog,
   commits sugeridos).
2. Após aprovação, iniciar o desenvolvimento da **v0.3.0 — Alpha**
   (Autograd, Computational Graph inicial, primeiras funcionalidades de
   redes neurais).

## Estrutura do projeto (v0.2.0)
```
tensorust/
├── Cargo.toml
├── Cargo.lock
├── README.md
├── CHANGELOG.md
├── ROADMAP.md
├── .gitignore
├── src/
│   ├── lib.rs
│   ├── tensor/
│   │   ├── mod.rs        # declarações de módulo + re-exports
│   │   ├── base.rs       # struct Tensor, TensorError, criação, indexação, reshape
│   │   ├── ops.rs        # operações matemáticas (v0.1.0)
│   │   ├── reductions.rs # mean, max, min (v0.2.0)
│   │   └── shape_ops.rs  # transpose, slice (v0.2.0)
│   └── bin/
│       └── tui.rs
└── tests/
    ├── tensor_tests.rs
    ├── tensor_ops_tests.rs
    └── tensor_v0_2_tests.rs
```
