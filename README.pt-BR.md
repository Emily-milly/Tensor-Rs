<div align="center">

# tensorust

**Um framework de deep learning construído do zero em Rust.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Rust Edition](https://img.shields.io/badge/edition-2021-orange.svg)](./Cargo.toml)
[![Version](https://img.shields.io/badge/version-0.2.1-blue.svg)](./CHANGELOG.md)
[![Status](https://img.shields.io/badge/status-desenvolvimento%20inicial-red.svg)](./ROADMAP.md)

[English](./README.md) · [Roadmap](./ROADMAP.md) · [Changelog](./CHANGELOG.md)

</div>

---

> **Aviso:** este é um projeto em estágio inicial, de caráter educacional
> (atualmente na `v0.2.0` de uma progressão planejada `v0.1.0 → v1.0.0`).
> **Não** está pronto para produção, ainda não suporta autograd nem
> treinamento de redes neurais, e o motor de tensores ainda não tem
> broadcasting. Veja [Status atual](#status-atual) para o que já funciona.

## Sumário

- [Por que o tensorust](#por-que-o-tensorust)
- [Status atual](#status-atual)
- [Roadmap](#roadmap)
- [Como começar](#como-começar)
- [Exemplo de uso](#exemplo-de-uso)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Contribuindo](#contribuindo)
- [Licença](#licença)

## Por que o tensorust

A maioria dos projetos de ML em Rust envolve um backend C/C++ já
existente (BLAS, LibTorch, etc.). O **tensorust é escrito inteiramente em
Rust**, incluindo o próprio motor matemático e de machine learning — sem
bindings FFI para PyTorch, TensorFlow ou BLAS. O objetivo é construir um
framework real e funcional progressivamente, uma versão de cada vez, com
testes e documentação em cada etapa, em vez de gerar um código enorme de
uma só vez.

O projeto evolui em três linhas de maturidade:

| Linha | Versões | Foco |
|---|---|---|
| 1 — Iniciais | `v0.1.0` – `v0.5.0` | Tensor Engine, operações fundamentais, autograd, redes neurais simples, primeira versão utilizável |
| 2 — Intermediárias | `v0.6.0` – `v0.10.0` | Broadcasting, autograd/grafo computacional mais completo, mais camadas e otimizadores, datasets, memória e desempenho, TUI mais rica |
| 3 — Avançadas | `v0.11.0` – `v1.0.0` | Arquitetura consolidada, operações tensoriais avançadas, paralelismo, backend otimizado, serialização de modelos, TUI completa, documentação e benchmarks |

## Status atual

**`v0.2.0` — Foundation.** O que já está implementado e testado:

- **Tensor Engine** (`src/tensor/base.rs`) — struct `Tensor` densa e
  multidimensional, armazenamento row-major, criação (`zeros`, `ones`,
  `scalar`, `from_vec`), indexação (`get`/`set`) e `reshape`.
- **Operações matemáticas fundamentais** (`src/tensor/ops.rs`) —
  elementwise `add`/`sub`/`mul`/`div`, operações escalares, negação,
  `sum` total e `matmul` 2D. Ainda sem broadcasting (previsto para a
  linha intermediária).
- **Reduções** (`src/tensor/reductions.rs`) — `mean()`, `max()`, `min()`.
- **Operações de shape** (`src/tensor/shape_ops.rs`) — `transpose()`
  para tensores 2D e `slice(dim, start, end)` ao longo de qualquer
  dimensão de um tensor N-D.
- **Uma interface de terminal real** (`src/bin/tensorust-tui`, construída
  com [ratatui](https://ratatui.rs)) demonstrando o motor interativamente.

**Ainda não implementado** (por escopo, não por esquecimento): autograd,
grafo computacional, camadas de rede neural, otimizadores, loops de
treinamento, broadcasting, paralelismo, serialização de modelos.

Toda versão vem com testes automatizados; veja o
[CHANGELOG.md](./CHANGELOG.md) para a contagem exata de testes e o
escopo de cada release.

## Roadmap

Plano completo versão a versão, incluindo o que já foi feito e o que
vem a seguir: veja **[ROADMAP.md](./ROADMAP.md)**.

## Como começar

Requer um toolchain Rust (compilado e testado com `rustc`/`cargo` 1.75+;
qualquer toolchain stable recente deve funcionar).

```bash
git clone https://github.com/Emily-milly/Tensor-Rs.git
cd Tensor-Rs

# Compilar e checar tipos
cargo check

# Rodar a suíte de testes completa (unitários + integração)
cargo test

# Rodar a demo interativa de terminal
cargo run --bin tensorust-tui
```

## Exemplo de uso

```rust
use tensorust::Tensor;

fn main() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let b = Tensor::ones(vec![2, 3]);

    let sum = a.add(&b).unwrap();
    println!("A + 1 = {:?}", sum.data());

    let transposed = a.transpose().unwrap();
    let product = a.matmul(&transposed).unwrap();
    println!("shape de A x A^T = {:?}", product.shape());

    println!("mean = {:.2}, max = {:.2}, min = {:.2}",
        a.mean().unwrap(), a.max().unwrap(), a.min().unwrap());
}
```

## Estrutura do projeto

```
tensorust/
├── Cargo.toml
├── README.md              # versão em inglês
├── README.pt-BR.md         # este arquivo
├── CHANGELOG.md
├── ROADMAP.md
├── LICENSE
├── src/
│   ├── lib.rs              # raiz da biblioteca
│   ├── tensor/
│   │   ├── mod.rs           # declarações de módulo + re-exports públicos
│   │   ├── base.rs          # struct Tensor, criação, indexação, reshape
│   │   ├── ops.rs           # operações matemáticas fundamentais
│   │   ├── reductions.rs    # mean, max, min
│   │   └── shape_ops.rs     # transpose, slice
│   └── bin/
│       └── tui.rs           # interface Ratatui (binário tensorust-tui)
└── tests/
    ├── tensor_tests.rs       # integração: Tensor Engine básico
    ├── tensor_ops_tests.rs   # integração: operações matemáticas
    └── tensor_v0_2_tests.rs  # integração: reduções, transpose, slice
```

## Contribuindo

Este projeto é desenvolvido atualmente versão por versão, com cada
release revisada antes da próxima começar — então o fluxo de trabalho e
as convenções ainda estão sendo estabelecidas. Issues e discussões são
bem-vindas; abra uma issue antes de enviar um pull request grande, para
alinhar o escopo com o estágio atual do roadmap. As mensagens de commit
seguem [Conventional Commits](https://www.conventionalcommits.org/).

## Licença

Licenciado sob a [Licença MIT](./LICENSE).
