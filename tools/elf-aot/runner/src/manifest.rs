// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Zero-dependency JSON parser for `pack-<build_id>.manifest.json` (v1 & v2).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use wasmtime::{Result, bail};

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct FuncEntry {
    pub pc_offset: u64,
    pub guest_va: u64,
    pub size: u64,
    pub export_name: String,
    pub has_br_table: bool,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct PackManifest {
    pub schema_version: u32,
    pub build_id: String,
    pub is_pie: bool,
    pub load_vaddr: u64,
    pub pc_base: u64,
    pub entry_vaddr: u64,
    pub abi_version: u32,
    pub reg_abi: bool,
    pub witness_global: String,
    pub elf_base_global: String,
    pub wasm_sha256: String,
    pub func_table: Vec<FuncEntry>,
}

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            JsonVal::Num(n) if *n >= 0.0 => Some(*n as u64),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v),
            _ => None,
        }
    }
    fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self {
            JsonVal::Obj(m) => Some(m),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => Ok(JsonVal::Str(self.parse_str()?)),
            Some(b't') => {
                self.expect_bytes(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') => {
                self.expect_bytes(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') => {
                self.expect_bytes(b"null")?;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            other => bail!("unexpected JSON token {other:?} at offset {}", self.pos),
        }
    }

    fn expect_bytes(&mut self, want: &[u8]) -> Result<()> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(want) {
            self.pos += want.len();
            Ok(())
        } else {
            bail!("expected {:?} at offset {}", std::str::from_utf8(want), self.pos)
        }
    }

    fn parse_str(&mut self) -> Result<String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            bail!("expected '\"' at offset {}", self.pos);
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    bail!("unterminated string escape");
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            bail!("truncated \\u escape");
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])?;
                        let code = u32::from_str_radix(hex, 16)?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => bail!("unsupported JSON escape \\{}", other as char),
                }
            } else {
                out.push(b as char);
            }
        }
        bail!("unterminated JSON string")
    }

    fn parse_num(&mut self) -> Result<JsonVal> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])?;
        let n: f64 = s.parse()?;
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> Result<JsonVal> {
        self.expect_bytes(b"[")?;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => bail!("expected ',' or ']' in JSON array, got {other:?}"),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal> {
        self.expect_bytes(b"{")?;
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let k = self.parse_str()?;
            self.expect_bytes(b":")?;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                other => bail!("expected ',' or '}}' in JSON object, got {other:?}"),
            }
        }
    }
}

pub fn parse_manifest_str(raw: &str) -> Result<PackManifest> {
    let mut p = Parser::new(raw);
    let root = p.parse_val()?;
    let obj = root
        .as_obj()
        .ok_or_else(|| wasmtime::format_err!("manifest root must be JSON object"))?;

    let schema_version = obj
        .get("schema_version")
        .and_then(JsonVal::as_u64)
        .unwrap_or(1) as u32;
    if schema_version != 1 && schema_version != 2 {
        bail!("unsupported manifest schema_version {schema_version}");
    }

    let build_id = obj
        .get("build_id")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();
    let is_pie = obj.get("is_pie").and_then(JsonVal::as_bool).unwrap_or(false);
    let pc_base = obj.get("pc_base").and_then(JsonVal::as_u64).unwrap_or(0);
    let load_vaddr = obj
        .get("load_vaddr")
        .and_then(JsonVal::as_u64)
        .unwrap_or(pc_base);
    let entry_vaddr = obj
        .get("entry_vaddr")
        .or_else(|| obj.get("elf_entry"))
        .and_then(JsonVal::as_u64)
        .unwrap_or(0);
    let abi_version = obj
        .get("abi_version")
        .and_then(JsonVal::as_u64)
        .unwrap_or(if schema_version >= 2 { 2 } else { 1 }) as u32;
    let reg_abi = obj.get("reg_abi").and_then(JsonVal::as_bool).unwrap_or(true);
    let witness_global = obj
        .get("witness_global")
        .and_then(JsonVal::as_str)
        .unwrap_or("g_seg_valid")
        .to_string();
    let elf_base_global = obj
        .get("elf_base_global")
        .and_then(JsonVal::as_str)
        .unwrap_or("g_elf_base")
        .to_string();
    let wasm_sha256 = obj
        .get("wasm_sha256")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();

    let raw_funcs = obj
        .get("func_table")
        .or_else(|| obj.get("functions"))
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| wasmtime::format_err!("manifest missing func_table/functions"))?;

    let mut func_table = Vec::with_capacity(raw_funcs.len());
    for item in raw_funcs {
        let Some(fo) = item.as_obj() else { continue };
        let pc_offset = fo.get("pc_offset").and_then(JsonVal::as_u64).unwrap_or(0);
        let guest_va = fo
            .get("guest_va")
            .and_then(JsonVal::as_u64)
            .unwrap_or_else(|| load_vaddr.wrapping_add(pc_offset));
        let size = fo
            .get("size")
            .or_else(|| fo.get("byte_len"))
            .and_then(JsonVal::as_u64)
            .unwrap_or(0);
        let export_name = fo
            .get("export_name")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .to_string();
        let has_br_table = fo
            .get("has_br_table")
            .and_then(JsonVal::as_bool)
            .unwrap_or(false);
        if !export_name.is_empty() {
            func_table.push(FuncEntry {
                pc_offset,
                guest_va,
                size,
                export_name,
                has_br_table,
            });
        }
    }

    Ok(PackManifest {
        schema_version,
        build_id,
        is_pie,
        load_vaddr,
        pc_base,
        entry_vaddr,
        abi_version,
        reg_abi,
        witness_global,
        elf_base_global,
        wasm_sha256,
        func_table,
    })
}

pub fn load_manifest(path: &Path) -> Result<PackManifest> {
    let raw = fs::read_to_string(path)?;
    parse_manifest_str(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_v2_manifest() {
        let s = r#"{
          "schema_version": 2,
          "build_id": "0856dcce34dcd093089577f787e03f7316a85e13",
          "is_pie": true,
          "load_vaddr": 0,
          "pc_base": 0,
          "entry_vaddr": 17700,
          "abi_version": 2,
          "reg_abi": true,
          "witness_global": "g_seg_valid",
          "elf_base_global": "g_elf_base",
          "wasm_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
          "func_table": [
            {"pc_offset": 17700, "guest_va": 17700, "size": 68, "export_name": "_start", "has_br_table": false},
            {"pc_offset": 20000, "guest_va": 20000, "size": 512, "export_name": "main", "has_br_table": true}
          ]
        }"#;
        let m = parse_manifest_str(s).unwrap();
        assert_eq!(m.schema_version, 2);
        assert!(m.is_pie);
        assert_eq!(m.load_vaddr, 0);
        assert_eq!(m.entry_vaddr, 17700);
        assert_eq!(m.func_table.len(), 2);
        assert_eq!(m.func_table[0].export_name, "_start");
        assert!(m.func_table[1].has_br_table);
    }
}
