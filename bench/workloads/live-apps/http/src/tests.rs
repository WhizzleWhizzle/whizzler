use super::*;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use std::task::{Context, Waker};
use tower::ServiceExt;

async fn request(app: &Router, uri: &str, status: StatusCode) -> String {
    let method = if uri == "/release" { "POST" } else { "GET" };
    let req = Request::builder().method(method).uri(uri);
    let req = req.body(Body::empty()).unwrap();
    let reply = app.clone().oneshot(req).await.unwrap();
    assert_eq!(reply.status(), status);
    let bytes = to_bytes(reply.into_body(), 256).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[tokio::test]
async fn pending_quote_keeps_its_sequence() {
    let app = router();
    let pid = std::process::id();
    let mut held = std::pin::pin!(request(&app, "/hold/2", StatusCode::OK));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(held.as_mut().poll(&mut cx).is_pending());
    request(&app, "/hold/2", StatusCode::CONFLICT).await;
    let fresh = request(&app, "/quote/2", StatusCode::OK).await;
    assert_eq!(fresh, format!("frame {pid} 2 5803\n"));
    assert_eq!(request(&app, "/release", StatusCode::OK).await, "released");
    assert_eq!(held.await, format!("frame {pid} 1 5803\n"));
    assert_eq!(request(&app, "/release", StatusCode::OK).await, "idle");
}
