#[inline(never)]
fn check(x: &bool, y: &Option<&u8>) {
    assert_eq!(y.is_some(), *x);
}

fn main() {
    check(std::hint::black_box(&false), std::hint::black_box(&None));
    check(std::hint::black_box(&true), std::hint::black_box(&Some(&42u8)));
    println!("issue21 ok");
}
