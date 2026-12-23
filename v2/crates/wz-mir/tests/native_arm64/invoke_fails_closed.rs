struct G(u32);
impl Drop for G { fn drop(&mut self) { println!("drop {}", self.0); } }
#[inline(never)] fn may_panic(x: u32) -> u32 { if x > 100 { panic!("big") } x + 1 }
fn main() { let g = G(std::env::args().count() as u32); let v = may_panic(g.0); println!("{v}"); }
