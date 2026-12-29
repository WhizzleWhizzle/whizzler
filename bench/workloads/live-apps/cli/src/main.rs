mod price;

use std::{env, io, process};

fn main() -> io::Result<()> {
    let pid = process::id();
    let mut args = env::args().skip(1);
    if let Some(mode) = args.next() {
        let units = args.next().and_then(|s| s.parse::<u32>().ok());
        if let ("--once", Some(n), None) = (mode.as_str(), units, args.next()) {
            println!("frame {pid} 1 {}", price::pickup(n));
            return Ok(());
        }
        eprintln!("usage: live-cli [--once UNITS]");
        process::exit(2);
    }

    println!("ready {pid}");
    let mut seq = 0_u64;
    for line in io::stdin().lines() {
        let line = line?;
        if line.trim() == "quit" {
            break;
        }
        match line.trim().parse::<u32>() {
            Ok(n) => {
                seq += 1;
                println!("frame {pid} {seq} {}", price::pickup(n));
            }
            Err(_) => println!("error {pid} {seq} expected unsigned units"),
        }
    }
    Ok(())
}
