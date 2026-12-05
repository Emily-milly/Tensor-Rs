use std::io;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Axis, Bar, BarChart, BarGroup, Block, Borders, Chart, Dataset, GraphType, Paragraph,
    Sparkline, Tabs,
};
use ratatui::{Frame, Terminal};

use tensorust::Tensor;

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
    line_points: Vec<(f64, f64)>,
    mean_line: Vec<(f64, f64)>,
    cumulative_sparkline: Vec<u64>,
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

        let line_points: Vec<(f64, f64)> = tensor_a
            .data()
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as f64, v))
            .collect();

        let last_x = (tensor_a.size().saturating_sub(1)) as f64;
        let mean_line = vec![(0.0, mean), (last_x, mean)];

        let mut running = 0.0;
        let cumulative_sparkline: Vec<u64> = tensor_a
            .data()
            .iter()
            .map(|&v| {
                running += v;
                (running.abs() * 10.0) as u64
            })
            .collect();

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
            line_points,
            mean_line,
            cumulative_sparkline,
        }
    }
}

struct App {
    tab_index: usize,
    tab_titles: Vec<&'static str>,
    demo: EngineDemo,
}

impl App {
    fn new() -> Self {
        App {
            tab_index: 0,
            tab_titles: vec!["Tensor Explorer", "Charts", "Architecture Preview"],
            demo: EngineDemo::run(),
        }
    }

    fn next_tab(&mut self) {
        self.tab_index = (self.tab_index + 1) % self.tab_titles.len();
    }

    fn prev_tab(&mut self) {
        self.tab_index = (self.tab_index + self.tab_titles.len() - 1) % self.tab_titles.len();
    }
}

fn main() -> io::Result<()> {
    let mut app = App::new();

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let result = run_app(&mut terminal, &mut app);

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    result
}

fn run_app<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
    app: &mut App,
) -> io::Result<()> {
    loop {
        terminal.draw(|frame| draw_ui(frame, app))?;

        if event::poll(Duration::from_millis(250))? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    match key.code {
                        KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                        KeyCode::Right | KeyCode::Tab | KeyCode::Char('l') => app.next_tab(),
                        KeyCode::Left | KeyCode::BackTab | KeyCode::Char('h') => app.prev_tab(),
                        _ => {}
                    }
                }
            }
        }
    }
}

fn draw_ui(frame: &mut Frame, app: &App) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(3),
        ])
        .split(frame.size());

    let tabs = Tabs::new(app.tab_titles.clone())
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("tensorust — Tensor Engine Demo"),
        )
        .select(app.tab_index)
        .style(Style::default().fg(Color::White))
        .highlight_style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        );
    frame.render_widget(tabs, chunks[0]);

    match app.tab_index {
        0 => draw_tensor_explorer(frame, chunks[1], &app.demo),
        1 => draw_charts(frame, chunks[1], &app.demo),
        _ => draw_architecture_preview(frame, chunks[1]),
    }

    let footer = Paragraph::new(Line::from(
        "←/→ ou h/l: trocar de aba   |   q / Esc: sair",
    ))
    .style(Style::default().fg(Color::DarkGray))
    .block(Block::default().borders(Borders::ALL));
    frame.render_widget(footer, chunks[2]);
}

fn heat_color(t: f64) -> Color {
    let t = t.clamp(0.0, 1.0);
    let r = (t * 255.0) as u8;
    let b = ((1.0 - t) * 255.0) as u8;
    Color::Rgb(r, 60, b)
}

fn draw_tensor_explorer(frame: &mut Frame, area: Rect, demo: &EngineDemo) {
    let chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(45), Constraint::Percentage(55)])
        .split(area);

    let info_text = vec![
        Line::from(Span::styled(
            "Tensor A",
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "  shape {:?} -> {:?}",
            demo.tensor_a.shape(),
            demo.tensor_a.data()
        )),
        Line::from(""),
        Line::from(Span::styled(
            "Tensor B",
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "  shape {:?} -> {:?}",
            demo.tensor_b.shape(),
            demo.tensor_b.data()
        )),
        Line::from(""),
        Line::from(format!(
            "A + ones = {:?}",
            demo.sum.data()
        )),
        Line::from(format!(
            "A x B (matmul) = shape {:?} -> {:?}",
            demo.matmul.shape(),
            demo.matmul.data()
        )),
        Line::from(format!(
            "transpose(A) = shape {:?} -> {:?}",
            demo.transposed.shape(),
            demo.transposed.data()
        )),
        Line::from(format!(
            "slice(A, dim=0, 1..2) = {:?}",
            demo.sliced_row.data()
        )),
        Line::from(""),
        Line::from(format!(
            "mean = {:.2}   max = {:.2}   min = {:.2}",
            demo.mean, demo.max, demo.min
        )),
    ];
    let info = Paragraph::new(info_text).block(
        Block::default()
            .borders(Borders::ALL)
            .title("Operações (dados reais)"),
    );
    frame.render_widget(info, chunks[0]);

    let range = (demo.max - demo.min).max(f64::EPSILON);
    let rows = demo.tensor_a.shape()[0];
    let cols = demo.tensor_a.shape()[1];
    let mut heatmap_lines = Vec::with_capacity(rows + 2);
    heatmap_lines.push(Line::from(""));
    for i in 0..rows {
        let mut spans = Vec::with_capacity(cols);
        for j in 0..cols {
            let v = demo.tensor_a.get(&[i, j]).unwrap();
            let t = (v - demo.min) / range;
            let color = heat_color(t);
            spans.push(Span::styled(
                format!(" {:>5.1} ", v),
                Style::default().fg(Color::Black).bg(color),
            ));
            spans.push(Span::raw(" "));
        }
        heatmap_lines.push(Line::from(spans));
    }
    heatmap_lines.push(Line::from(""));
    heatmap_lines.push(Line::from(Span::styled(
        "azul = valor baixo   vermelho = valor alto",
        Style::default().fg(Color::DarkGray),
    )));

    let heatmap = Paragraph::new(heatmap_lines)
        .alignment(Alignment::Center)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("Heatmap de Tensor A"),
        );
    frame.render_widget(heatmap, chunks[1]);
}

fn draw_charts(frame: &mut Frame, area: Rect, demo: &EngineDemo) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage(40),
            Constraint::Percentage(40),
            Constraint::Percentage(20),
        ])
        .split(area);

    let bars: Vec<Bar> = demo
        .tensor_a
        .data()
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            Bar::default()
                .value((v * 10.0).round() as u64)
                .label(Line::from(format!("a{}", i)))
                .text_value(format!("{:.1}", v))
        })
        .collect();
    let bar_chart = BarChart::default()
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("Tensor A — valores (barras escaladas x10 para altura)"),
        )
        .data(BarGroup::default().bars(&bars))
        .bar_width(5)
        .bar_gap(2)
        .bar_style(Style::default().fg(Color::Cyan))
        .value_style(Style::default().fg(Color::Black).bg(Color::Cyan));
    frame.render_widget(bar_chart, chunks[0]);

    let datasets = vec![
        Dataset::default()
            .name("A[i]")
            .style(Style::default().fg(Color::Yellow))
            .graph_type(GraphType::Line)
            .data(&demo.line_points),
        Dataset::default()
            .name("mean")
            .style(Style::default().fg(Color::Magenta))
            .graph_type(GraphType::Line)
            .data(&demo.mean_line),
    ];
    let max_x = (demo.tensor_a.size().saturating_sub(1)) as f64;
    let y_upper = demo.max.max(demo.mean) + 1.0;
    let y_lower = demo.min.min(demo.mean) - 1.0;
    let chart = Chart::new(datasets)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("A[i] por índice, com linha de média"),
        )
        .x_axis(
            Axis::default()
                .title("índice")
                .style(Style::default().fg(Color::Gray))
                .bounds([0.0, max_x.max(1.0)]),
        )
        .y_axis(
            Axis::default()
                .title("valor")
                .style(Style::default().fg(Color::Gray))
                .bounds([y_lower, y_upper]),
        );
    frame.render_widget(chart, chunks[1]);

    let sparkline = Sparkline::default()
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("Soma cumulativa de A (tendência)"),
        )
        .data(&demo.cumulative_sparkline)
        .style(Style::default().fg(Color::Green));
    frame.render_widget(sparkline, chunks[2]);
}

fn draw_architecture_preview(frame: &mut Frame, area: Rect) {
    let banner = vec![
        Line::from(Span::styled(
            "⚠ PREVIEW — isto é só um diagrama estático, não calcula nada.",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            "Camadas de rede neural, autograd e treinamento ainda não existem no projeto.",
            Style::default().fg(Color::Yellow),
        )),
        Line::from(""),
        Line::from("  ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐"),
        Line::from("  │  Input   │ --> │  Dense   │ --> │  ReLU    │ --> │  Output  │"),
        Line::from("  │ (n feat) │     │ (hidden) │     │(ativação)│     │(n classes│"),
        Line::from("  └──────────┘     └──────────┘     └──────────┘     └──────────┘"),
        Line::from(""),
        Line::from("  Fluxo de dados planejado: forward pass pelas camadas acima,"),
        Line::from("  seguido de backward pass via autograd, para calcular gradientes"),
        Line::from("  e atualizar os pesos de cada camada Dense."),
    ];

    let paragraph = Paragraph::new(banner)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("Architecture Preview (não funcional)"),
        )
        .alignment(Alignment::Left);
    frame.render_widget(paragraph, area);
}
