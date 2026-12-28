use labels::metric as distance;

fn query(term: &str) -> String {
    format!("q0:{}", term.trim())
}

// Both monomorphizations must switch together, even through the alias.
fn panel(n: u16) -> String {
    format!("{}:{}", distance(n), labels::badge(u32::from(n)))
}

fn main() {
    let draft = String::from(" draft ");
    let prefix = if cfg!(feature = "banner") {
        "on"
    } else {
        "off"
    };
    let saved: fn(u16) -> String = panel;
    for (count, line) in std::io::stdin().lines().enumerate() {
        line.unwrap();
        println!(
            "frame {} {:p} {count} {prefix}|{}|{}",
            std::process::id(),
            draft.as_ptr(),
            query(&draft),
            saved(3)
        );
    }
}
