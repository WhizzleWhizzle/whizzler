use crate::fixture::{Event, digest, events};
use ::tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, duplex};
use ::tokio::runtime::{Builder, Runtime};
use ::tokio::sync::{RwLock, Semaphore, broadcast, mpsc, oneshot, watch};
use ::tokio::task::JoinSet;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use std::sync::Arc;

pub struct Input {
    rt: Runtime,
    rows: Vec<Event>,
    lines: Vec<u8>,
}

pub fn prepare(seed: u32) -> Input {
    let rt = Builder::new_current_thread().build().unwrap();
    let rows = events(seed);
    let lines = rows
        .iter()
        .map(|r| format!("{} {}\n", r.id, r.path))
        .collect::<String>()
        .into_bytes();
    Input { rt, rows, lines }
}

// Hyper drives both ends of a persistent HTTP/1 connection, including backpressure.
// The service consumes each POST and echoes the parsed target and request body.
pub fn http_roundtrip(data: &Input) -> u64 {
    data.rt.block_on(async {
        let (client, server) = duplex(1024);
        let service = service_fn(|req: Request<hyper::body::Incoming>| async move {
            let (parts, body) = req.into_parts();
            assert_eq!(parts.method, "POST");
            let body = body.collect().await?.to_bytes();
            let mut reply = Response::new(Full::new(body));
            reply
                .headers_mut()
                .insert("x-route", parts.uri.path().parse().unwrap());
            Ok::<_, hyper::Error>(reply)
        });
        let server = ::tokio::spawn(
            hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(server), service),
        );
        let (mut tx, conn) = hyper::client::conn::http1::handshake(TokioIo::new(client))
            .await
            .unwrap();
        let client = ::tokio::spawn(conn);
        let mut results = Vec::new();
        for row in &data.rows {
            let body = Bytes::from(serde_json::to_vec(row).unwrap());
            let req = Request::post(row.path.as_str())
                .header("host", "store.test")
                .body(Full::new(body.clone()))
                .unwrap();
            tx.ready().await.unwrap();
            let res = tx.send_request(req).await.unwrap();
            assert_eq!(res.status(), 200);
            assert_eq!(res.headers()["x-route"], row.path.as_str());
            let echoed = res.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(echoed, body);
            results.push(digest(echoed));
        }
        drop(tx);
        client.await.unwrap().unwrap();
        server.await.unwrap().unwrap();
        digest(results)
    })
}

pub fn bounded_queue(data: &Input) -> u64 {
    data.rt.block_on(async {
        let (tx, mut rx) = mpsc::channel(8);
        let producer = async {
            for row in &data.rows {
                tx.send(row.id).await.unwrap();
            }
            drop(tx);
        };
        let consumer = async {
            let mut ids = Vec::new();
            while let Some(id) = rx.recv().await {
                ids.push(id);
            }
            ids
        };
        let (_, ids) = ::tokio::join!(producer, consumer);
        assert!(ids.iter().copied().eq(data.rows.iter().map(|r| r.id)));
        digest(ids)
    })
}

pub fn actor_rpc(data: &Input) -> u64 {
    data.rt.block_on(async {
        let (tx, mut rx) = mpsc::channel::<(u32, u32, oneshot::Sender<u64>)>(8);
        let actor = ::tokio::spawn(async move {
            let mut totals = [0u64; 24];
            while let Some((tenant, bytes, reply)) = rx.recv().await {
                let total = &mut totals[tenant as usize];
                *total += u64::from(bytes);
                reply.send(*total).unwrap();
            }
        });
        let mut values = Vec::new();
        for row in &data.rows {
            let (reply, result) = oneshot::channel();
            tx.send((row.tenant, row.bytes, reply)).await.unwrap();
            let value = result.await.unwrap();
            assert!(value >= u64::from(row.bytes));
            values.push(value);
        }
        drop(tx);
        actor.await.unwrap();
        digest(values)
    })
}

pub fn broadcast(data: &Input) -> u64 {
    data.rt.block_on(async {
        let (tx, mut first) = broadcast::channel(data.rows.len());
        let mut second = tx.subscribe();
        for row in &data.rows {
            assert_eq!(tx.send((row.id, row.status)).unwrap(), 2);
        }
        drop(tx);
        let mut seen = Vec::new();
        while let Ok(item) = first.recv().await {
            assert_eq!(second.recv().await.unwrap(), item);
            seen.push(item);
        }
        assert_eq!(seen.len(), data.rows.len());
        digest(seen)
    })
}

pub fn config_watch(data: &Input) -> u64 {
    data.rt.block_on(async {
        let (tx, mut rx) = watch::channel(0);
        let mut revisions = Vec::new();
        for batch in data.rows.chunks(4) {
            for row in batch {
                tx.send(row.id).unwrap();
            }
            rx.changed().await.unwrap();
            let latest = *rx.borrow_and_update();
            assert_eq!(latest, batch.last().unwrap().id);
            revisions.push(latest);
        }
        digest(revisions)
    })
}

pub fn limited_tasks(data: &Input) -> u64 {
    data.rt.block_on(async {
        let slots = Arc::new(Semaphore::new(8));
        let mut jobs = JoinSet::new();
        for row in &data.rows {
            let permit = slots.clone().acquire_owned().await.unwrap();
            let row = row.clone();
            jobs.spawn(async move {
                let _permit = permit;
                ::tokio::task::yield_now().await;
                (row.id, digest(row))
            });
        }
        let mut completed = Vec::new();
        while let Some(job) = jobs.join_next().await {
            completed.push(job.unwrap());
        }
        assert_eq!(slots.available_permits(), 8);
        assert_eq!(completed.len(), data.rows.len());
        completed.sort_unstable();
        digest(completed)
    })
}

pub fn shared_cache(data: &Input) -> u64 {
    data.rt.block_on(async {
        let cache = RwLock::new([None; 24]);
        let mut reads = Vec::new();
        for row in &data.rows {
            let key = row.tenant as usize;
            let old = cache.read().await[key];
            if old.is_none() || row.status >= 400 {
                cache.write().await[key] = Some(row.id);
            }
            reads.push(cache.read().await[key].unwrap());
        }
        assert_eq!(reads[0], data.rows[0].id);
        digest(reads)
    })
}

pub fn framed_io(data: &Input) -> u64 {
    data.rt.block_on(async {
        let (mut tx, mut rx) = duplex(64);
        let send = async {
            for row in &data.rows {
                tx.write_u32(row.path.len() as u32).await.unwrap();
                tx.write_all(row.path.as_bytes()).await.unwrap();
            }
            tx.shutdown().await.unwrap();
        };
        let receive = async {
            let mut out = Vec::new();
            for row in &data.rows {
                let len = rx.read_u32().await.unwrap() as usize;
                assert_eq!(len, row.path.len());
                let mut frame = vec![0; len];
                rx.read_exact(&mut frame).await.unwrap();
                assert_eq!(frame, row.path.as_bytes());
                out.push(frame);
            }
            out
        };
        digest(::tokio::join!(send, receive).1)
    })
}

pub fn read_lines(data: &Input) -> u64 {
    data.rt.block_on(async {
        let mut reader = BufReader::with_capacity(47, data.lines.as_slice()).lines();
        let mut ids = Vec::new();
        while let Some(line) = reader.next_line().await.unwrap() {
            ids.push(line.split_once(' ').unwrap().0.parse::<u64>().unwrap());
        }
        assert!(ids.iter().copied().eq(data.rows.iter().map(|r| r.id)));
        digest(ids)
    })
}

pub fn fan_in(data: &Input) -> u64 {
    data.rt.block_on(async {
        let (tx, mut rx) = mpsc::channel(16);
        let mut workers = JoinSet::new();
        for batch in data.rows.chunks(32) {
            let tx = tx.clone();
            let batch = batch.to_owned();
            workers.spawn(async move {
                for row in batch {
                    tx.send((row.tenant, row.bytes)).await.unwrap();
                }
            });
        }
        drop(tx);
        let mut totals = [0u64; 24];
        while let Some((tenant, bytes)) = rx.recv().await {
            totals[tenant as usize] += u64::from(bytes);
        }
        while let Some(result) = workers.join_next().await {
            result.unwrap();
        }
        assert_eq!(
            totals.iter().sum::<u64>(),
            data.rows.iter().map(|r| u64::from(r.bytes)).sum::<u64>()
        );
        digest(totals)
    })
}
