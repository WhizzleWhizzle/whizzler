//! Compiled into the private host. A single admission lock covers both
//! accepting a connection and running its entire synchronous handler.
use std::{
    io::{self, Write},
    net::{TcpListener, TcpStream},
    os::fd::AsFd,
    sync::Mutex,
    time::Duration,
};

static PAUSED: Mutex<bool> = Mutex::new(false);

pub fn inherited() -> TcpListener {
    // The driver gives this host a duplicate of its bound socket as stdin.
    // No untrusted descriptor number is parsed or converted with from_raw_fd.
    let socket = TcpListener::from(io::stdin().as_fd().try_clone_to_owned().unwrap());
    assert!(socket.local_addr().unwrap().ip().is_loopback());
    socket.set_nonblocking(true).unwrap();
    socket
}

pub fn run(listener: TcpListener, handle: fn(&mut TcpStream)) {
    loop {
        let pause = PAUSED.lock().unwrap();
        if !*pause {
            match listener.accept() {
                Ok((mut client, _)) => {
                    client.set_nonblocking(false).unwrap();
                    handle(&mut client);
                    drop(client);
                    continue;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => (),
                Err(e) => panic!("native accept failed: {e}"),
            }
        }
        drop(pause);
        std::thread::sleep(Duration::from_millis(2));
    }
}

pub(super) fn set(paused: bool, control: &mut impl Write) -> io::Result<()> {
    let Ok(mut state) = PAUSED.try_lock() else {
        return control.write_all(b"B");
    };
    *state = paused;
    if let Err(e) = control.write_all(b".") {
        *state = false;
        return Err(e);
    }
    Ok(())
}
