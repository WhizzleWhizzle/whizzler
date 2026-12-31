//! Borrow the leaf of a Rust symbol without formatting a demangled path.
//! Unknown encodings must leave the original ABI name intact.

pub(crate) fn short_subprogram_name(raw: &str) -> &str {
    let name = raw.strip_prefix("__").or_else(|| raw.strip_prefix('_'));
    let Some(name) = name else { return raw };
    let leaf = if let Some(path) = name.strip_prefix("ZN") {
        legacy(path)
    } else if let Some(path) = name.strip_prefix('R') {
        V0 {
            rest: path,
            len: path.len(),
            path_starts: Vec::new(),
            ty_starts: Vec::new(),
            const_starts: Vec::new(),
        }
        .symbol()
    } else {
        None
    };
    leaf.filter(|s| !s.is_empty()).unwrap_or(raw)
}

fn component<'a>(rest: &mut &'a str, v0: bool) -> Option<&'a str> {
    // A zero in v0 is a complete length, even before another identifier.
    let n = if v0 && rest.starts_with('0') {
        1
    } else {
        rest.bytes().take_while(u8::is_ascii_digit).count()
    };
    let len = rest[..n].parse::<usize>().ok()?;
    let mut bytes = &rest[n..];
    if v0 {
        bytes = bytes.strip_prefix('_').unwrap_or(bytes);
    }
    let (part, tail) = bytes.split_at_checked(len)?;
    *rest = tail;
    Some(part)
}

fn legacy(mut rest: &str) -> Option<&str> {
    let mut leaf: Option<&str> = None;
    loop {
        let part = component(&mut rest, false)?;
        if part.is_empty() {
            return None;
        }
        if let Some(tail) = rest.strip_prefix('E') {
            let hash = part.strip_prefix('h')?;
            if hash.len() != 16
                || !hash.bytes().all(|b| b.is_ascii_hexdigit())
                || !(tail.is_empty() || tail.starts_with('.'))
            {
                return None;
            }
            return leaf.filter(|s| !s.contains(['$', '{', '}', '.']));
        }
        leaf = Some(part);
    }
}

// See https://doc.rust-lang.org/rustc/symbol-mangling/v0.html
// Consume complete productions so a type argument, impl or instantiating
// crate cannot replace the item name. Depth is bounded on untrusted input.
struct V0<'a> {
    rest: &'a str,
    len: usize,
    // Sorted by start byte offset; `.1` flips to `true` only once the production completes.
    path_starts: Vec<(usize, bool)>,
    ty_starts: Vec<(usize, bool)>,
    const_starts: Vec<(usize, bool)>,
}

fn has_completed(starts: &[(usize, bool)], target: usize) -> bool {
    starts
        .binary_search_by_key(&target, |&(pos, _)| pos)
        .ok()
        .is_some_and(|i| starts[i].1)
}

impl<'a> V0<'a> {
    fn symbol(mut self) -> Option<&'a str> {
        let leaf = self.path(96)?;
        if self.rest.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
            self.path(96)?;
        }
        (self.rest.is_empty() || self.rest.starts_with(['.', '$'])).then_some(leaf)
    }

    fn eat(&mut self, c: char) -> bool {
        if let Some(rest) = self.rest.strip_prefix(c) {
            self.rest = rest;
            true
        } else {
            false
        }
    }

    fn byte(&mut self) -> Option<u8> {
        let b = *self.rest.as_bytes().first()?;
        self.rest = self.rest.get(1..)?;
        Some(b)
    }

    fn number(&mut self) -> Option<u64> {
        if self.eat('_') {
            return Some(0);
        }
        let mut n = 0u64;
        loop {
            let digit = match self.byte()? {
                b @ b'0'..=b'9' => b - b'0',
                b @ b'a'..=b'z' => b - b'a' + 10,
                b @ b'A'..=b'Z' => b - b'A' + 36,
                b'_' => return n.checked_add(1),
                _ => return None,
            };
            n = n.checked_mul(62)?.checked_add(u64::from(digit))?;
        }
    }

    fn optional_number(&mut self, tag: char) -> Option<()> {
        if self.eat(tag) {
            self.number()?;
        }
        Some(())
    }

    fn ident(&mut self) -> Option<&'a str> {
        self.optional_number('s')?;
        let encoded = self.eat('u');
        let ident = component(&mut self.rest, true)?;
        if ident.bytes().any(|b| b.is_ascii() && !b.is_ascii_alphanumeric() && b != b'_') {
            return None;
        }
        // A Punycode parent is fine, but its encoded leaf needs a demangler.
        Some(if encoded { "" } else { ident })
    }

    fn check_backref(&mut self, check_ty: bool, check_const: bool) -> Option<()> {
        // The B was consumed. Only prior *completed* node starts of a matching grammar
        // kind are valid (RFC 2603 forbids referencing an unfinished enclosing ancestor),
        // and we never re-walk referenced nodes (avoiding exponential blowup).
        let start = self.len - self.rest.len() - 1;
        let target = usize::try_from(self.number()?).ok()?;
        let valid_target = if check_const {
            has_completed(&self.const_starts, target)
        } else if check_ty {
            has_completed(&self.ty_starts, target) || has_completed(&self.path_starts, target)
        } else {
            has_completed(&self.path_starts, target)
        };
        (target < start && valid_target).then_some(())
    }

    fn path(&mut self, depth: u8) -> Option<&'a str> {
        let d = depth.checked_sub(1)?;
        let pos = self.len - self.rest.len();
        let tag = self.byte()?;
        let entry_idx = if tag != b'B' {
            let idx = self.path_starts.len();
            self.path_starts.push((pos, false));
            Some(idx)
        } else {
            None
        };
        let leaf = match tag {
            b'C' => {
                self.optional_number('n')?;
                self.ident()?
            }
            b'N' if self.byte()?.is_ascii_alphabetic() => {
                self.path(d)?;
                self.ident()?
            }
            tag @ (b'M' | b'X' | b'Y') => {
                if tag != b'Y' {
                    self.optional_number('s')?;
                    self.path(d)?;
                }
                self.ty(d)?;
                if tag != b'M' {
                    self.path(d)?;
                }
                ""
            }
            b'I' => {
                let leaf = self.path(d)?;
                while !self.eat('E') {
                    if self.eat('L') {
                        self.number()?;
                    } else if self.eat('K') {
                        self.constant(d)?;
                    } else {
                        self.ty(d)?;
                    }
                }
                leaf
            }
            b'B' => {
                self.check_backref(false, false)?;
                ""
            }
            _ => return None,
        };
        if let Some(idx) = entry_idx {
            self.path_starts[idx].1 = true;
        }
        Some(leaf)
    }

    fn ty(&mut self, depth: u8) -> Option<()> {
        let d = depth.checked_sub(1)?;
        let pos = self.len - self.rest.len();
        let first = *self.rest.as_bytes().first()?;
        if first == b'B' {
            self.byte()?;
            return self.check_backref(true, false);
        }
        let idx = self.ty_starts.len();
        self.ty_starts.push((pos, false));
        match first {
            b'a'..=b'z' => {
                self.byte()?;
            }
            b'R' | b'Q' | b'P' | b'O' | b'S' | b'A' => {
                let tag = self.byte()?;
                if matches!(tag, b'R' | b'Q') {
                    self.optional_number('L')?;
                }
                self.ty(d)?;
                if tag == b'A' {
                    self.constant(d)?;
                }
            }
            b'T' | b'F' => {
                let function = self.byte()? == b'F';
                if function {
                    self.optional_number('G')?;
                    self.eat('U');
                    if self.eat('K') && !self.eat('C') {
                        component(&mut self.rest, true)?;
                    }
                }
                while !self.eat('E') {
                    self.ty(d)?;
                }
                if function {
                    self.ty(d)?;
                }
            }
            b'D' => {
                self.byte()?;
                self.optional_number('G')?;
                while !self.eat('E') {
                    self.path(d)?;
                    while self.eat('p') {
                        component(&mut self.rest, true)?;
                        self.ty(d)?;
                    }
                }
                self.eat('L').then_some(())?;
                self.number()?;
            }
            _ => {
                self.path(d)?;
            }
        }
        self.ty_starts[idx].1 = true;
        Some(())
    }

    fn constant(&mut self, depth: u8) -> Option<()> {
        let pos = self.len - self.rest.len();
        if self.eat('B') {
            return self.check_backref(false, true);
        }
        let idx = self.const_starts.len();
        self.const_starts.push((pos, false));
        if !self.eat('p') {
            self.ty(depth)?;
            self.eat('n');
            while !self.eat('_') {
                self.byte()?.is_ascii_hexdigit().then_some(())?;
            }
        }
        self.const_starts[idx].1 = true;
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::short_subprogram_name as leaf;

    #[test]
    fn borrows_legacy_and_v0_item_names() {
        for (symbol, expected) in [
            ("_ZN4core3ptr13drop_in_place17h0123456789abcdefE", "drop_in_place"),
            ("__ZN9$LT$T$GT$3fmt17h0123456789abcdefE", "fmt"),
            ("_RNvCs123_3app4main", "main"),
            ("__RNvCn0_3app3_foo", "foo"),
            ("_RNvC3apps_4poll", "poll"),
            ("_RNvMC3appNtB2_4Type3new", "new"),
            ("_RNvXs_NtC3app3modNtB6_1TC4Show3fmt", "fmt"),
            ("_RNvYRhC6Future4poll", "poll"),
            ("_RINvNtCs123_4core3ptr13drop_in_placeNtC3app5StateEC4main", "drop_in_place"),
            ("_RINvC3app3runL_Ahj10_Kj2_E.llvm.123", "run"),
            ("_RNvNCNvC3app4main03run", "run"),
            ("_RINvC3app3runTFhEuDC4ShowEL_EE", "run"),
        ] {
            assert_eq!(leaf(symbol), expected, "{symbol}");
        }
    }

    #[test]
    fn retains_plain_escaped_anonymous_and_invalid_names() {
        for raw in [
            "foo", "_foo", "_ZN3fooE", "_ZN3foo17h0123456789abcdegE",
            "_ZN3app4$LT$17h0123456789abcdefE", "_ZN3app11{{closure}}17h0123456789abcdefE",
            "_R", "_RB_", "_RNvC3app0", "_RNvC3app4mainbad", "_RINvC3app3foo",
            "_RNvC3app1é", "_RNvC3app9999999999999999999999999foo", "_RNvC3appu3abc",
            "_RNvMBzz_1T3foo", "_RNvCs!_3app4main", "_RNvC1a3fooB0_",
            "_RNvB_3foo", "_RINvC3app3runTB1_EE", "_RINvC3app3runTBb_EE",
        ] {
            assert_eq!(leaf(raw), raw);
        }
        let deep = format!("_R{}C3app{}", "Nv".repeat(512), "1x".repeat(512));
        assert_eq!(leaf(&deep), deep);
    }
}
