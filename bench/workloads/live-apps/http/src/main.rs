mod delivery;
#[cfg(test)]
mod tests;

use axum::Router;
use axum::extract::State;
use axum::routing::{get, post};
use std::sync::Arc;
use tokio::sync::{Mutex, oneshot};

#[derive(Default)]
struct Orders {
    seq: u64,
    pending: Option<oneshot::Sender<()>>,
}

type Store = Arc<Mutex<Orders>>;

async fn release(State(store): State<Store>) -> &'static str {
    match store.lock().await.pending.take() {
        Some(tx) => tx.send(()).map_or("cancelled", |()| "released"),
        None => "idle",
    }
}

fn router() -> Router {
    Router::new()
        .route("/quote/{units}", get(delivery::quote))
        .route("/hold/{units}", get(delivery::quote))
        .route("/release", post(release))
        .with_state(Store::default())
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let app = router();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    println!("ready {} {}", std::process::id(), listener.local_addr()?);
    axum::serve(listener, app).await
}
