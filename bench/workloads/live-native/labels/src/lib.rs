pub fn metric<T: Into<u32>>(n: T) -> u32 {
    n.into() + 1
}

pub fn badge(n: u32) -> String {
    format!("<{}>", metric(n))
}
