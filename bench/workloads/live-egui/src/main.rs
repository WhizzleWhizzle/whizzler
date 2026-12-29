mod action;
mod headless;

use eframe::egui;

const SIZE: [f32; 2] = [340.0, 140.0];

fn mount() -> impl FnMut(&mut egui::Ui) -> egui::Pos2 {
    let pid = std::process::id();
    let mut count = 0;
    let mut first = true;
    move |ui| {
        egui::CentralPanel::default()
            .show(ui, |ui| {
                let space = ui.ctx().input(|input| input.key_pressed(egui::Key::Space));
                let button = ui.button("Increment (Space)");
                let activated = button.clicked() || space;
                if activated {
                    count = action::increment(count);
                }
                if first || activated {
                    first = false;
                    let title = format!("Counter {count} (PID {pid})");
                    ui.ctx()
                        .send_viewport_cmd(egui::ViewportCommand::Title(title));
                }
                ui.heading(format!("Count: {count}"));
                button.rect.center()
            })
            .inner
    }
}

fn main() -> eframe::Result {
    let mut app = mount();
    if std::env::args().nth(1).as_deref() == Some("--headless") {
        headless::run(app);
        return Ok(());
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size(SIZE),
        ..Default::default()
    };
    eframe::run_ui_native("Counter", options, move |ui, _| {
        app(ui);
    })
}
