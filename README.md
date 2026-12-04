# tensorust

Um framework de deep learning construído do zero em Rust, desenvolvido de
forma progressiva e versionada: de um protótipo mínimo (`v0.1.0`) até uma
versão estável e utilizável (`v1.0.0`).

> **Status atual:** `v0.1.0` — Prototype. Veja [ROADMAP.md](./ROADMAP.md)
> para o plano completo de versões e [CHANGELOG.md](./CHANGELOG.md) para o
> histórico de mudanças.

## Visão geral

O `tensorust` é escrito **inteiramente em Rust**, incluindo o motor
matemático e de machine learning (sem bindings para bibliotecas C/C++ como
BLAS, PyTorch ou TensorFlow). O projeto evolui em três linhas de
maturidade:

| Linha | Versões | Foco |
|---|---|---|
| 1 — Iniciais | v0.1.0 – v0.5.0 | Tensor Engine, operações básicas, Autograd, redes neurais simples, primeira versão utilizável |
| 2 — Intermediárias | v0.6.0 – v0.10.0 | Evolução de Tensor Engine, Autograd, NN Engine, otimizadores, datasets, memória, desempenho, TUI |
| 3 — Avançadas | v0.11.0 – v1.0.0 | Arquitetura consolidada, operações avançadas, paralelismo, backend otimizado, serialização, TUI completa, documentação e benchmarks |

## O que já existe (v0.1.0)

- **Tensor Engine básico** (`src/tensor/mod.rs`): estrutura `Tensor` densa,
  multidimensional, com armazenamento row-major, criação (`zeros`, `ones`,
  `scalar`, `from_vec`), indexação (`get`/`set`) e `reshape`.
- **Operações matemáticas fundamentais** (`src/tensor/ops.rs`): soma,
  subtração, multiplicação e divisão elementwise; operações escalares;
  negação; soma total (`sum`); multiplicação de matrizes 2D (`matmul`).
  Broadcasting ainda **não** está implementado (previsto para a Linha 2).
- **Interface Ratatui inicial** (`src/bin/tensorust-tui`): terminal
  interativo real que demonstra o Tensor Engine (cria tensores, soma e
  multiplica matrizes, exibe o resultado), com saída via tecla `q`.

O que **ainda não existe** (propositalmente, por escopo de versão):
Autograd, grafo computacional, camadas de rede neural, otimizadores,
treinamento, broadcasting, paralelismo, serialização de modelos.

## Como compilar e rodar

Requer Rust (testado com `rustc`/`cargo` 1.75+).

```bash
# Compilar e checar
cargo check

# Rodar todos os testes (unitários + integração)
cargo test

# Rodar a interface de demonstração (TUI)
cargo run --bin tensorust-tui
```

## Estrutura do projeto

```
tensorust/
├── Cargo.toml
├── README.md
├── CHANGELOG.md
├── ROADMAP.md
├── src/
│   ├── lib.rs              # raiz da biblioteca
│   ├── tensor/
│   │   ├── mod.rs           # struct Tensor, criação, indexação, reshape
│   │   └── ops.rs           # operações matemáticas fundamentais
│   └── bin/
│       └── tui.rs           # interface Ratatui (binário tensorust-tui)
└── tests/
    ├── tensor_tests.rs       # testes de integração do Tensor Engine
    └── tensor_ops_tests.rs   # testes de integração das operações matemáticas
```

## Licença

A definir.
