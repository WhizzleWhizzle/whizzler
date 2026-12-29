//! Shared by the two temporary builds. All Rust objects stay with their
//! allocating image. The counter binder borrows only the storage of
//! process-lifetime atomic words, never a Rust object or its ownership.

use std::ffi::c_void;

pub type Start = unsafe extern "C" fn(*const u8, usize) -> Task;
// A synchronous renderer borrows UTF-8 and the output callback for one call.
pub type Render = unsafe extern "C" fn(*const u8, usize, usize, Output) -> bool;
pub type Bind = unsafe extern "C" fn(*const *mut usize, usize) -> bool;

#[repr(C)]
pub struct Task {
    pub data: *mut c_void,
    pub poll: unsafe extern "C" fn(*mut c_void, WakeToken, Output) -> i32,
    pub free: unsafe extern "C" fn(*mut c_void),
}

#[repr(C)]
pub struct Output {
    pub target: *mut c_void,
    pub send: unsafe extern "C" fn(*mut c_void, *const u8, usize),
}

// One owned wake reference per poll. It may outlive the future.
#[repr(C)]
pub struct WakeToken {
    pub data: *const c_void,
    pub wake: unsafe extern "C" fn(*const c_void),
    pub release: unsafe extern "C" fn(*const c_void),
}

pub trait Value: Sized {
    fn put(&self, out: &mut Vec<u8>);
    fn get(bytes: &mut &[u8]) -> Self;
}

fn take<'a>(input: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (part, rest) = input.split_at(n);
    *input = rest;
    part
}

macro_rules! numbers {
    ($($t:ty),+) => { $(impl Value for $t {
        fn put(&self, out: &mut Vec<u8>) {out.extend_from_slice(&self.to_le_bytes());}
        fn get(bytes: &mut &[u8]) -> Self {
            Self::from_le_bytes(take(bytes,std::mem::size_of::<Self>()).try_into().unwrap())
        }
    })+ };
}
numbers!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64
);
impl Value for bool {
    fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
    fn get(bytes: &mut &[u8]) -> Self {
        match u8::get(bytes) {
            0 => false,
            1 => true,
            _ => panic!("invalid boolean"),
        }
    }
}
impl Value for char {
    fn put(&self, out: &mut Vec<u8>) {
        (*self as u32).put(out)
    }
    fn get(bytes: &mut &[u8]) -> Self {
        Self::from_u32(u32::get(bytes)).unwrap()
    }
}
impl Value for String {
    fn put(&self, out: &mut Vec<u8>) {
        self.len().put(out);
        out.extend_from_slice(self.as_bytes());
    }
    fn get(bytes: &mut &[u8]) -> Self {
        let n = usize::get(bytes);
        String::from_utf8(take(bytes, n).to_vec()).unwrap()
    }
}
impl<T: Value> Value for Vec<T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.len().put(out);
        for t in self {
            t.put(out)
        }
    }
    fn get(bytes: &mut &[u8]) -> Self {
        (0..usize::get(bytes)).map(|_| T::get(bytes)).collect()
    }
}
impl<T: Value> Value for Option<T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.is_some().put(out);
        if let Some(x) = self {
            x.put(out)
        }
    }
    fn get(bytes: &mut &[u8]) -> Self {
        bool::get(bytes).then(|| T::get(bytes))
    }
}
impl<T: Value, E: Value> Value for Result<T, E> {
    fn put(&self, out: &mut Vec<u8>) {
        self.is_ok().put(out);
        match self {
            Ok(x) => x.put(out),
            Err(e) => e.put(out),
        }
    }
    fn get(bytes: &mut &[u8]) -> Self {
        if bool::get(bytes) {
            Ok(T::get(bytes))
        } else {
            Err(E::get(bytes))
        }
    }
}
macro_rules! tuple {
    ($($i:tt $t:ident),+) => {
        impl<$($t:Value),+> Value for ($($t,)+) {
            fn put(&self,out:&mut Vec<u8>){ $( self.$i.put(out); )+ }
            fn get(bytes:&mut &[u8])->Self { ($($t::get(bytes),)+) }
        }
    }
}
tuple!(0 A);
tuple!(0 A,1 B);
tuple!(0 A,1 B,2 C);
tuple!(0 A,1 B,2 C,3 D);
impl Value for () {
    fn put(&self, _: &mut Vec<u8>) {}
    fn get(_: &mut &[u8]) -> Self {}
}
