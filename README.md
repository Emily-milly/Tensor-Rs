<div align="center">

# tensorust

**A deep learning framework built from scratch in Rust.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Rust Edition](https://img.shields.io/badge/edition-2021-orange.svg)](./Cargo.toml)
[![Version](https://img.shields.io/badge/version-0.2.1-blue.svg)](./CHANGELOG.md)
[![Status](https://img.shields.io/badge/status-early%20development-red.svg)](./ROADMAP.md)

[Português](./README.pt-BR.md) · [Roadmap](./ROADMAP.md) · [Changelog](./CHANGELOG.md)

</div>

---

> **Heads up:** this is an early-stage, learning-oriented project
> (currently `v0.2.0` of a planned `v0.1.0 → v1.0.0` progression). It is
> **not** production-ready, does not yet support autograd or neural
> network training, and its tensor engine has no broadcasting yet. See
> [Current status](#current-status) below for exactly what works today.

## Table of contents

- [Why tensorust](#why-tensorust)
- [Current status](#current-status)
- [Roadmap](#roadmap)
- [Getting started](#getting-started)
- [Usage example](#usage-example)
- [Project structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## Why tensorust

Most Rust ML projects wrap an existing C/C++ backend (BLAS, LibTorch,
etc.). **tensorust is written entirely in Rust**, including the math and
machine learning engine itself — no FFI bindings to PyTorch, TensorFlow,
or BLAS. The goal is to build a real, working framework progressively,
one versioned release at a time, with tests and documentation at every
step, rather than generating a large codebase all at once.

The project evolves across three maturity lines:

| Line | Versions | Focus |
|---|---|---|
| 1 — Early | `v0.1.0` – `v0.5.0` | Tensor engine, fundamental ops, autograd, simple neural networks, first usable version |
| 2 — Intermediate | `v0.6.0` – `v0.10.0` | Broadcasting, a fuller autograd/computational graph, more layers & optimizers, datasets, memory & performance work, a richer TUI |
| 3 — Advanced | `v0.11.0` – `v1.0.0` | Consolidated architecture, advanced tensor ops, parallelism, an optimized backend, model serialization, a complete TUI, docs & benchmarks |

## Current status

**`v0.2.0` — Foundation.** What's implemented and tested today:

- **Tensor engine** (`src/tensor/base.rs`) — a dense, multi-dimensional
  `Tensor`, row-major storage, creation (`zeros`, `ones`, `scalar`,
  `from_vec`), indexing (`get`/`set`), and `reshape`.
- **Fundamental math operations** (`src/tensor/ops.rs`) — elementwise
  `add`/`sub`/`mul`/`div`, scalar ops, negation, total `sum`, and 2D
  `matmul`. No broadcasting yet (planned for the intermediate line).
- **Reductions** (`src/tensor/reductions.rs`) — `mean()`, `max()`, `min()`.
- **Shape operations** (`src/tensor/shape_ops.rs`) — `transpose()` for 2D
  tensors, and `slice(dim, start, end)` along any single dimension of an
  N-D tensor.
- **A real terminal UI** (`src/bin/tensorust-tui`, built with
  [ratatui](https://ratatui.rs)) demonstrating the engine interactively.

**Not implemented yet** (by design, not oversight): autograd, a
computational graph, neural network layers, optimizers, training loops,
broadcasting, parallelism, model serialization.

Every version ships with automated tests; see [CHANGELOG.md](./CHANGELOG.md)
for the exact test counts and scope of each release.

## Roadmap

Full version-by-version plan, including what's done and what's next:
see **[ROADMAP.md](./ROADMAP.md)**.

## Getting started

Requires a Rust toolchain (built and tested with `rustc`/`cargo` 1.75+;
any recent stable toolchain should work).

```bash
git clone https://github.com/Emily-milly/Tensor-Rs.git
cd Tensor-Rs

# Build & type-check
cargo check

# Run the full test suite (unit + integration)
cargo test

# Run the interactive terminal demo
cargo run --bin tensorust-tui
```

## Usage example

```rust
use tensorust::Tensor;

fn main() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let b = Tensor::ones(vec![2, 3]);

    let sum = a.add(&b).unwrap();
    println!("A + 1 = {:?}", sum.data());

    let transposed = a.transpose().unwrap();
    let product = a.matmul(&transposed).unwrap();
    println!("A x A^T shape = {:?}", product.shape());

    println!("mean = {:.2}, max = {:.2}, min = {:.2}",
        a.mean().unwrap(), a.max().unwrap(), a.min().unwrap());
}
```

## Project structure

```
tensorust/
├── Cargo.toml
├── README.md              # this file
├── README.pt-BR.md        # Portuguese version
├── CHANGELOG.md
├── ROADMAP.md
├── LICENSE
├── src/
│   ├── lib.rs              # library root
│   ├── tensor/
│   │   ├── mod.rs           # module declarations + public re-exports
│   │   ├── base.rs          # Tensor struct, creation, indexing, reshape
│   │   ├── ops.rs           # fundamental math operations
│   │   ├── reductions.rs    # mean, max, min
│   │   └── shape_ops.rs     # transpose, slice
│   └── bin/
│       └── tui.rs           # ratatui interface (tensorust-tui binary)
└── tests/
    ├── tensor_tests.rs       # integration: core tensor engine
    ├── tensor_ops_tests.rs   # integration: math operations
    └── tensor_v0_2_tests.rs  # integration: reductions, transpose, slice
```

## Contributing

This project is currently developed version by version, with each
release reviewed before the next one starts — so the workflow and
conventions are still being established. Issues and discussion are
welcome; please open an issue before submitting a large pull request so
the scope can be aligned with the current roadmap stage. Commit messages
follow [Conventional Commits](https://www.conventionalcommits.org/).

## License

Licensed under the [MIT License](./LICENSE).
