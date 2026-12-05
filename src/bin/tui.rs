//! Interface Ratatui inicial — v0.1.0 (Prototype).
//!
//! Escopo proposital desta versão: uma tela única, estática na lógica
//! (sem loop de treinamento, pois Autograd/NN ainda não existem — ver
//! v0.3.0 e v0.4.0), que demonstra o Tensor Engine e as operações
//! matemáticas fundamentais já implementadas, dentro de um terminal
//! interativo real (entra em modo raw, desenha com ratatui, sai com 'q').
//!
//! Não é um "placeholder": a TUI é funcional — renderiza, aceita input
//! de teclado e restaura o terminal corretamente ao sair.

use std::io;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph};
use ratatui::{Frame, Terminal};

use tensorust::Tensor;

/// Resultado de uma pequena demonstração do Tensor Engine, calculado uma
/// única vez na inicialização e exibido na tela.
struct EngineDemo {
    tensor_a: Tensor,
    tensor_b: Tensor,
    sum: Tensor,
    matmul: Tensor,
    mean: f64,
    max: f64,
    min: f64,
    transposed: Tensor,
    sliced_row: Tensor,
}

impl EngineDemo {
    fn run() -> Self {
        let tensor_a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3])
            .expect("shape válido para tensor_a");
        let tensor_b = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0], vec![3, 2])
            .expect("shape válido para tensor_b");

        let sum_operand = Tensor::ones(vec![2, 3]);
        let sum = tensor_a.add(&sum_operand).expect("shapes compatíveis");
        let matmul = tensor_a.matmul(&tensor_b).expect("dimensões compatíveis");
        let mean = tensor_a.mean().expect("tensor não vazio");
        let max = tensor_a.max().expect("tensor não vazio");
        let min = tensor_a.min().expect("tensor não vazio");
        let transposed = tensor_a.transpose().expect("tensor_a é 2D");
        let sliced_row = tensor_a.slice(0, 1, 2).expect("linha 1 existe em tensor_a");

        EngineDemo {
            tensor_a,
            tensor_b,
            sum,
            matmul,
            mean,
            max,
            min,
            transposed,
            sliced_row,
        }
    }
}

fn main() -> io::Result<()> {
    let demo = EngineDemo::run();

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let result = run_app(&mut terminal, &demo);

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    result
}

fn run_app<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
    demo: &EngineDemo,
) -> io::Result<()> {
    loop {
        terminal.draw(|frame| draw_ui(frame, demo))?;

        if event::poll(Duration::from_millis(250))? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press && key.code == KeyCode::Char('q') {
                    return Ok(());
                }
            }
        }
    }
}

fn draw_ui(frame: &mut Frame, demo: &EngineDemo) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(3),
        ])
        .split(frame.size());

    let title = Paragraph::new(Line::from(vec![Span::styled(
        "tensorust v0.2.0 — Tensor Engine Demo (Foundation)",
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )]))
    .block(Block::default().borders(Borders::ALL));
    frame.render_widget(title, chunks[0]);

    let body_text = vec![
        Line::from(format!(
            "Tensor A (shape {:?}): {:?}",
            demo.tensor_a.shape(),
            demo.tensor_a.data()
        )),
        Line::from(format!(
            "Tensor B (shape {:?}): {:?}",
            demo.tensor_b.shape(),
            demo.tensor_b.data()
        )),
        Line::from(""),
        Line::from(Span::styled(
            "A + ones (elementwise):",
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(format!("  {:?}", demo.sum.data())),
        Line::from(Span::styled(
            "A x B (matmul):",
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "  shape {:?} -> {:?}",
            demo.matmul.shape(),
            demo.matmul.data()
        )),
        Line::from(""),
        Line::from(Span::styled(
            "Reduções sobre A (novo em v0.2.0):",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "  mean = {:.3}   max = {:.3}   min = {:.3}",
            demo.mean, demo.max, demo.min
        )),
        Line::from(Span::styled(
            "transpose(A) (novo em v0.2.0):",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "  shape {:?} -> {:?}",
            demo.transposed.shape(),
            demo.transposed.data()
        )),
        Line::from(Span::styled(
            "slice(A, dim=0, 1..2) (novo em v0.2.0):",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "  shape {:?} -> {:?}",
            demo.sliced_row.shape(),
            demo.sliced_row.data()
        )),
    ];
    let body = Paragraph::new(body_text).block(
        Block::default()
            .borders(Borders::ALL)
            .title("Tensor Engine — Operações"),
    );
    frame.render_widget(body, chunks[1]);

    let footer = Paragraph::new(Line::from("Pressione 'q' para sair"))
        .style(Style::default().fg(Color::DarkGray))
        .block(Block::default().borders(Borders::ALL));
    frame.render_widget(footer, chunks[2]);
}
