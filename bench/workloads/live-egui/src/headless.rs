use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2, ViewportCommand};

#[derive(Default)]
struct Window {
    ctx: egui::Context,
    button: Pos2,
    title: String,
}

impl Window {
    fn frame(&mut self, app: &mut impl FnMut(&mut egui::Ui) -> Pos2, events: Vec<Event>) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, super::SIZE.into())),
            events,
            ..Default::default()
        };
        let output = self.ctx.run_ui(input, |ui| {
            self.button = app(ui);
        });
        for cmd in &output.viewport_output[&egui::ViewportId::ROOT].commands {
            if let ViewportCommand::Title(title) = cmd {
                self.title.clone_from(title);
            }
        }
        output.drop_without_applying_deltas();
    }

    fn send(&mut self, app: &mut impl FnMut(&mut egui::Ui) -> Pos2, command: &str) {
        match command {
            "idle" => self.frame(app, vec![]),
            "click" => {
                let pos = self.button;
                let pointer = |pressed| Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                };
                self.frame(app, vec![Event::PointerMoved(pos), pointer(true)]);
                self.frame(app, vec![pointer(false)]);
            }
            "space" => {
                for pressed in [true, false] {
                    self.frame(
                        app,
                        vec![Event::Key {
                            key: Key::Space,
                            physical_key: Some(Key::Space),
                            pressed,
                            repeat: false,
                            modifiers: Modifiers::NONE,
                        }],
                    );
                }
            }
            _ => panic!("expected idle, click or space, got {command:?}"),
        }
    }
}

pub fn run(mut app: impl FnMut(&mut egui::Ui) -> Pos2) {
    let mut window = Window::default();
    let pid = std::process::id();
    let commands = std::iter::once(Ok("idle".to_owned())).chain(std::io::stdin().lines());
    for (seq, line) in commands.enumerate() {
        window.send(&mut app, &line.unwrap());
        println!("frame {pid} {seq} \"{}\"", window.title);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn button_and_space_share_state_across_frames() {
        let mut app = crate::mount();
        let mut window = Window::default();
        let pid = std::process::id();
        for (command, count) in [
            ("idle", 0),
            ("click", 1),
            ("idle", 1),
            ("space", 2),
            ("space", 3),
            ("click", 4),
        ] {
            window.send(&mut app, command);
            assert_eq!(window.title, format!("Counter {count} (PID {pid})"));
        }
    }
}
