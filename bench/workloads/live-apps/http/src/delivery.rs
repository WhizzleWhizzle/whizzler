use super::Store;
use axum::extract::{Path, State};
use axum::http::{StatusCode, Uri};
use tokio::sync::oneshot;

pub(super) async fn quote(
    State(store): State<Store>,
    Path(units): Path<u32>,
    uri: Uri,
) -> Result<String, StatusCode> {
    let pid = std::process::id();
    let subtotal = rates::subtotal(units);
    let mut orders = store.lock().await;
    let hold = uri.path().starts_with("/hold/");
    if hold && orders.pending.as_ref().is_some_and(|tx| !tx.is_closed()) {
        return Err(StatusCode::CONFLICT);
    }
    orders.seq += 1;
    let seq = orders.seq;
    if hold {
        let (tx, rx) = oneshot::channel();
        orders.pending = Some(tx);
        drop(orders);
        println!("held {pid} {seq}");
        rx.await.map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    }
    let total = subtotal + 3401;
    Ok(format!("frame {pid} {seq} {total}\n"))
}
