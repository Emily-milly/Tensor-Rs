# ROADMAP — tensorust

> Este documento substitui o esquema anterior de "Versão/Etapa" por um
> esquema de versionamento semântico (SemVer) profissional, de `v0.1.0`
> até `v1.0.0`, conforme decisão registrada em 2026-12-04.

Framework de deep learning em Rust, desenvolvido progressivamente em três
linhas de maturidade, cada uma com cinco versões.

## Versão atual
**v0.1.0 — Prototype** ✅ implementada, aguardando revisão/aprovação para
avançar para v0.2.0.

---

## Linha 1 — Versões iniciais

### v0.1.0 — Prototype ✅ CONCLUÍDA
- [x] Estrutura inicial do projeto (crate único: lib + bin `tensorust-tui`).
- [x] Tensor Engine básico (struct `Tensor`, criação, indexação, reshape).
- [x] Operações matemáticas fundamentais (elementwise, escalares, matmul 2D).
- [x] Interface Ratatui inicial (demo interativa do Tensor Engine).
- [x] 28 testes automatizados (22 unitários + 6 integração), todos passando.
- [x] README.md, CHANGELOG.md, ROADMAP.md.

### v0.2.0 — Foundation ⏳ PRÓXIMA (aguardando autorização)
- [ ] Melhor organização interna (possível separação em módulos mais
      granulares, revisão de API pública).
- [ ] Expansão das operações de tensores (ex.: operações de redução além
      de `sum` — `mean`, `max`, `min`; transposição explícita; slicing
      básico).
- [ ] Primeiros testes automatizados *formalizados* (organização de
      suites, possivelmente propriedades/edge cases adicionais).
- [ ] Melhorias na interface Ratatui (mais informações, melhor layout).

### v0.3.0 — Alpha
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
- `cargo check`: ✅ OK (v0.1.0).
- `cargo test`: ✅ 28/28 testes passando (v0.1.0).
  - 22 testes unitários (`src/tensor/mod.rs` + `src/tensor/ops.rs`).
  - 6 testes de integração (`tests/tensor_tests.rs` +
    `tests/tensor_ops_tests.rs`).
- `cargo build` (lib + bin `tensorust-tui`): ✅ OK.

## Próximos objetivos
1. Aguardar sua revisão e aprovação da v0.1.0 (código, testes, changelog,
   commits sugeridos).
2. Após aprovação, iniciar o desenvolvimento da **v0.2.0 — Foundation**.

## Estrutura do projeto (v0.1.0)
```
tensorust/
├── Cargo.toml
├── README.md
├── CHANGELOG.md
├── ROADMAP.md
├── .gitignore
├── src/
│   ├── lib.rs
│   ├── tensor/
│   │   ├── mod.rs
│   │   └── ops.rs
│   └── bin/
│       └── tui.rs
└── tests/
    ├── tensor_tests.rs
    └── tensor_ops_tests.rs
```
