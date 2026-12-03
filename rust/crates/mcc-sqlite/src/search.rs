use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};
use rusqlite::{Connection, OpenFlags, params_from_iter};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::schema::{
    CHUNK_DICT_MIN_SAMPLES, CHUNK_DICT_SIZE, CHUNK_DIGEST_BYTES, CHUNK_DIVISOR, CHUNK_LEVEL,
    CHUNK_MAX_BYTES, CHUNK_MIN_BYTES, FLAG_TESTED, SEARCH_INDEX_SCHEMA_VERSION,
    configure_ro_connection, init_search_schema, search_schema_version,
};
use crate::zstd_codec::{compress_zstd, decompress_zstd, sha256_bytes, train_dictionary};

type Blake2b128 = Blake2b<U16>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SearchSupport {
    pub supported: bool,
    pub sqlite_version: String,
    pub fts5_trigram: bool,
    pub fts5vocab: bool,
    pub unhex: bool,
    pub math_ln: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermPlan {
    pub probe: Vec<u8>,
    pub grams: Vec<String>,
    pub exact: bool,
}

#[derive(Debug, Clone)]
pub struct BlobUnits {
    pub sha: [u8; 32],
    pub fields: i64,
    pub units: Vec<(i64, String)>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SearchHit {
    pub blob_key: i64,
    pub sha: String,
    pub fields: i64,
    pub matched_mask: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SearchResponse {
    pub query: String,
    pub terms: Vec<String>,
    pub hits: Vec<SearchHit>,
    pub chunks_tested: usize,
    pub chunks_matched: usize,
    pub vocab_terms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SearchIndexStats {
    pub path: String,
    pub schema_version: Option<i64>,
    pub chunks: i64,
    pub chunk_dicts: i64,
    pub blobs: i64,
    pub units: i64,
    pub links: i64,
    pub vocab_terms: i64,
    pub support: SearchSupport,
}

/// Compute `requests-search.db` path beside `requests.db` (`requests.db` -> `requests-search.db`).
pub fn search_index_path(log_path: &Path) -> PathBuf {
    let stem = log_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("requests");
    let ext = log_path.extension().and_then(|s| s.to_str());
    let file_name = match ext {
        Some(e) if !e.is_empty() => format!("{stem}-search.{e}"),
        _ => format!("{stem}-search"),
    };
    log_path.with_file_name(file_name)
}

/// Probe in-memory SQLite capabilities required by `requests-search.db`.
pub fn check_search_support() -> SearchSupport {
    let sqlite_version = rusqlite::version().to_string();
    let Ok(conn) = Connection::open_in_memory() else {
        return SearchSupport {
            supported: false,
            sqlite_version,
            fts5_trigram: false,
            fts5vocab: false,
            unhex: false,
            math_ln: false,
            error: Some("failed to open in-memory sqlite".to_string()),
        };
    };

    let trigram_ok = conn
        .execute_batch(
            "CREATE VIRTUAL TABLE probe USING fts5(text, content='', contentless_delete=1, tokenize='trigram case_sensitive 1', detail=none);
             INSERT INTO probe (rowid, text) VALUES (1, 'abcd'), (2, 'ABCD');",
        )
        .is_ok();

    let found_match = if trigram_ok {
        conn.query_row(
            "SELECT rowid FROM probe WHERE probe MATCH '\"abc\" AND \"bcd\"'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .ok()
            == Some(1)
            && conn
                .execute("DELETE FROM probe WHERE rowid = 1", [])
                .is_ok()
    } else {
        false
    };

    let vocab_ok = if trigram_ok {
        conn.execute(
            "CREATE VIRTUAL TABLE probe_vocab USING fts5vocab(probe, row)",
            [],
        )
        .is_ok()
            && conn
                .query_row("SELECT COUNT(*) FROM probe_vocab", [], |r| {
                    r.get::<_, i64>(0)
                })
                .ok()
                == Some(2)
    } else {
        false
    };

    let unhex_ok = conn
        .query_row("SELECT unhex('00ff')", [], |r| r.get::<_, Vec<u8>>(0))
        .ok()
        == Some(vec![0x00, 0xFF]);

    let math_ln = conn
        .query_row("SELECT LN(2.0)", [], |r| r.get::<_, f64>(0))
        .is_ok();

    let supported = found_match && vocab_ok && unhex_ok;
    let error = if supported {
        None
    } else {
        Some(format!(
            "SQLite {sqlite_version} missing search index requirements (trigram={found_match}, fts5vocab={vocab_ok}, unhex={unhex_ok})"
        ))
    };

    SearchSupport {
        supported,
        sqlite_version,
        fts5_trigram: found_match,
        fts5vocab: vocab_ok,
        unhex: unhex_ok,
        math_ln,
        error,
    }
}

/// Content-defined newline-aligned chunking (`cut_chunks` parity).
pub fn cut_chunks(data: &[u8]) -> Vec<&[u8]> {
    let mut chunks = Vec::new();
    let size = data.len();
    let mut start = 0;
    while start < size {
        let end = chunk_end(data, start, size);
        chunks.push(&data[start..end]);
        start = end;
    }
    chunks
}

fn chunk_end(data: &[u8], start: usize, size: usize) -> usize {
    let probe = start + CHUNK_MIN_BYTES - 1;
    if probe >= size {
        return size;
    }
    let Some(rel_nl) = data[probe..size].iter().position(|&b| b == b'\n') else {
        return size;
    };
    let mut newline = probe + rel_nl;
    let mut line_start = match data[start..probe].iter().rposition(|&b| b == b'\n') {
        Some(pos) => start + pos + 1,
        None => start,
    };
    loop {
        let end = newline + 1;
        if crc32fast::hash(&data[line_start..end]) % CHUNK_DIVISOR == 0
            || end - start >= CHUNK_MAX_BYTES
        {
            return end;
        }
        line_start = end;
        match data[end..size].iter().position(|&b| b == b'\n') {
            Some(rel) => newline = end + rel,
            None => return size,
        }
    }
}

/// Blake2b-128 chunk content digest (`_DIGEST_BYTES = 16`).
pub fn chunk_digest(chunk: &[u8]) -> [u8; CHUNK_DIGEST_BYTES] {
    let digest = Blake2b128::digest(chunk);
    let mut out = [0u8; CHUNK_DIGEST_BYTES];
    out.copy_from_slice(&digest);
    out
}

/// Classify a chunk for trigram indexing (`_chunk_flags` parity: ASCII-only lowercase).
pub fn chunk_flags(chunk: &[u8]) -> (i64, Option<String>) {
    if chunk.contains(&0) {
        return (FLAG_TESTED, None);
    }
    let folded_bytes = chunk.to_ascii_lowercase();
    let Ok(folded) = std::str::from_utf8(&folded_bytes) else {
        return (FLAG_TESTED, None);
    };
    if folded.chars().count() < 3 {
        return (FLAG_TESTED, None);
    }
    (0, Some(folded.to_string()))
}

/// Serialize ordered chunk IDs as little-endian `u32` manifest bytes.
pub fn manifest_to_bytes(ids: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ids.len() * 4);
    for &id in ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

/// Deserialize little-endian `u32` manifest bytes into chunk IDs.
pub fn bytes_to_manifest(bytes: &[u8]) -> Result<Vec<u32>> {
    if bytes.len() % 4 != 0 {
        bail!("invalid manifest length: {}", bytes.len());
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Plan distinct whitespace-separated query words (`plan_terms` parity).
pub fn plan_terms(q: &str) -> Vec<TermPlan> {
    let mut plans = Vec::new();
    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    for term in q.split_whitespace() {
        let probe = term.as_bytes().to_ascii_lowercase();
        if !seen.insert(probe.clone()) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&probe) else {
            plans.push(TermPlan {
                probe,
                grams: Vec::new(),
                exact: false,
            });
            continue;
        };
        let chars: Vec<char> = text.chars().collect();
        if text.contains('\0') || chars.len() < 3 {
            plans.push(TermPlan {
                probe,
                grams: Vec::new(),
                exact: false,
            });
            continue;
        }
        let mut gram_set = BTreeSet::new();
        for win in chars.windows(3) {
            let mut g = String::with_capacity(6);
            for &ch in win {
                g.push(ch);
            }
            gram_set.insert(g);
        }
        plans.push(TermPlan {
            probe,
            grams: gram_set.into_iter().collect(),
            exact: chars.len() == 3,
        });
    }
    plans
}

pub fn fts_query(grams: &[String]) -> String {
    grams
        .iter()
        .map(|g| format!("\"{}\"", g.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" AND ")
}

/// Extract searchable units `(fields_mask, [(field_idx, text)])` from a packed body JSON blob.
pub fn extract_search_units(raw: &[u8]) -> Option<BlobUnits> {
    let text = std::str::from_utf8(raw).ok()?;
    let Value::Object(map) = serde_json::from_str::<Value>(text).ok()? else {
        return None;
    };
    let mut fields: i64 = 0;
    let mut units = Vec::new();
    for (pos, &short) in ["i", "o", "t", "c"].iter().enumerate() {
        let Some(val) = map.get(short) else {
            continue;
        };
        fields |= 1 << pos;
        let extracted = if short == "c" {
            let mut parts = Vec::new();
            collect_strings(val, &mut parts);
            parts.join("\n")
        } else if let Some(s) = val.as_str() {
            s.to_string()
        } else {
            continue;
        };
        if !extracted.is_empty() {
            units.push((pos as i64, extracted));
        }
    }
    Some(BlobUnits {
        sha: sha256_bytes(raw),
        fields,
        units,
    })
}

fn collect_strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(s) => out.push(s.clone()),
        Value::Array(items) => {
            for item in items {
                collect_strings(item, out);
            }
        }
        Value::Object(map) => {
            for val in map.values() {
                collect_strings(val, out);
            }
        }
        _ => {}
    }
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

pub struct RequestSearchStore {
    path: PathBuf,
    conn: Connection,
}

impl RequestSearchStore {
    /// Open or create `requests-search.db` beside `log_path`.
    pub fn open_for_log(log_path: &Path) -> Result<Self> {
        let path = search_index_path(log_path);
        Self::open_path(&path)
    }

    /// Open or create an index at an explicit `requests-search.db` path.
    pub fn open_path(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create search db dir {}", parent.display()))?;
        }
        let conn =
            Connection::open(path).with_context(|| format!("open search db {}", path.display()))?;
        init_search_schema(&conn)?;
        Ok(Self {
            path: path.to_path_buf(),
            conn,
        })
    }

    /// Open an existing `requests-search.db` read-only.
    pub fn open_read_only(path: &Path) -> Result<Self> {
        if !path.is_file() {
            bail!("search db does not exist: {}", path.display());
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(path, flags)
            .with_context(|| format!("open search db read-only {}", path.display()))?;
        configure_ro_connection(&conn, path)?;
        let ver = search_schema_version(&conn)?;
        if ver != Some(SEARCH_INDEX_SCHEMA_VERSION) {
            bail!("unsupported search db schema version: {ver:?}");
        }
        Ok(Self {
            path: path.to_path_buf(),
            conn,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load active chunk dictionary `(dict_id, dict_bytes)` if one has been trained.
    fn load_dicts(&self) -> Result<(i64, HashMap<i64, Vec<u8>>)> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, content FROM chunk_dicts ORDER BY id")?;
        let mut rows = stmt.query([])?;
        let mut dicts = HashMap::new();
        let mut active = 0;
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let content: Vec<u8> = row.get(1)?;
            dicts.insert(id, content);
            active = id;
        }
        Ok((active, dicts))
    }

    /// Train the chunk dictionary once enough chunks exist (`CHUNK_DICT_MIN_SAMPLES`).
    pub fn train_dictionary_if_due(&mut self) -> Result<bool> {
        self.train_dictionary_with_min_samples(CHUNK_DICT_MIN_SAMPLES)
    }

    /// Train the chunk dictionary once at least `min_samples` chunks exist and none is active yet.
    pub fn train_dictionary_with_min_samples(&mut self, min_samples: usize) -> Result<bool> {
        let (active_dict_id, dicts) = self.load_dicts()?;
        if active_dict_id > 0 {
            return Ok(false);
        }
        let min_needed = min_samples.max(1);
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))?;
        if (count as usize) < min_needed {
            return Ok(false);
        }
        let step = ((count as usize) / min_needed).max(1) as i64;
        let limit = (min_needed * 2) as i64;
        let mut samples_owned: Vec<Vec<u8>> = Vec::new();
        {
            let mut stmt = self
                .conn
                .prepare("SELECT dict_id, data FROM chunks WHERE id % ?1 = 0 LIMIT ?2")?;
            let mut rows = stmt.query(rusqlite::params![step, limit])?;
            while let Some(row) = rows.next()? {
                let dict_id: i64 = row.get(0)?;
                let data: Vec<u8> = row.get(1)?;
                let dict = if dict_id > 0 {
                    dicts.get(&dict_id).map(Vec::as_slice)
                } else {
                    None
                };
                if let Ok(plain) = decompress_zstd(&data, dict)
                    && !plain.is_empty()
                {
                    samples_owned.push(plain);
                }
            }
        }
        if samples_owned.is_empty() {
            return Ok(false);
        }
        let sample_refs: Vec<&[u8]> = samples_owned.iter().map(Vec::as_slice).collect();
        let Ok(content) = train_dictionary(&sample_refs, CHUNK_DICT_SIZE) else {
            return Ok(false);
        };
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        self.conn.execute(
            "INSERT INTO chunk_dicts (created_at, content) VALUES (?1, ?2)",
            rusqlite::params![now, content],
        )?;
        Ok(true)
    }

    /// Index unseen blobs into `blobs`, `chunks`, `grams`, `units`, and `links`.
    pub fn add_blobs(&mut self, blobs: &[BlobUnits]) -> Result<(usize, usize)> {
        if blobs.is_empty() {
            return Ok((0, 0));
        }
        let (active_dict_id, dicts) = self.load_dicts()?;
        let active_dict = dicts.get(&active_dict_id).map(Vec::as_slice);

        let tx = self.conn.transaction()?;
        let mut inserted_blobs = 0usize;
        let mut inserted_chunks = 0usize;

        let mut blob_keys: HashMap<[u8; 32], i64> = HashMap::new();
        let mut fresh_blobs: Vec<&BlobUnits> = Vec::new();
        for blob in blobs {
            if blob_keys.contains_key(&blob.sha) {
                continue;
            }
            let existing: Option<i64> = tx
                .query_row(
                    "SELECT key FROM blobs WHERE sha = ?1",
                    [blob.sha.as_slice()],
                    |r| r.get(0),
                )
                .ok();
            if existing.is_some() {
                continue;
            }
            tx.execute(
                "INSERT INTO blobs (sha, fields) VALUES (?1, ?2)",
                rusqlite::params![blob.sha.as_slice(), blob.fields],
            )?;
            let key = tx.last_insert_rowid();
            blob_keys.insert(blob.sha, key);
            fresh_blobs.push(blob);
            inserted_blobs += 1;
        }

        if fresh_blobs.is_empty() {
            tx.commit()?;
            return Ok((0, 0));
        }

        let mut chunk_texts: HashMap<[u8; CHUNK_DIGEST_BYTES], Vec<u8>> = HashMap::new();
        let mut unit_digests: Vec<([u8; 32], i64, Vec<[u8; CHUNK_DIGEST_BYTES]>)> = Vec::new();

        for blob in &fresh_blobs {
            for (field, text) in &blob.units {
                let mut digests = Vec::new();
                for chunk in cut_chunks(text.as_bytes()) {
                    let digest = chunk_digest(chunk);
                    chunk_texts.entry(digest).or_insert_with(|| chunk.to_vec());
                    digests.push(digest);
                }
                unit_digests.push((blob.sha, *field, digests));
            }
        }

        let mut chunk_ids: HashMap<[u8; CHUNK_DIGEST_BYTES], i64> = HashMap::new();
        for digest in chunk_texts.keys() {
            let existing: Option<i64> = tx
                .query_row(
                    "SELECT id FROM chunks WHERE digest = ?1",
                    [digest.as_slice()],
                    |r| r.get(0),
                )
                .ok();
            if let Some(id) = existing {
                chunk_ids.insert(*digest, id);
            }
        }

        let mut grams_to_insert: Vec<(i64, String)> = Vec::new();
        for (digest, chunk) in &chunk_texts {
            if chunk_ids.contains_key(digest) {
                continue;
            }
            let (flags, folded) = chunk_flags(chunk);
            let compressed = compress_zstd(chunk, CHUNK_LEVEL, active_dict)?;
            tx.execute(
                "INSERT INTO chunks (digest, flags, dict_id, data) VALUES (?1, ?2, ?3, ?4)",
                rusqlite::params![digest.as_slice(), flags, active_dict_id, compressed],
            )?;
            let chunk_id = tx.last_insert_rowid();
            chunk_ids.insert(*digest, chunk_id);
            if let Some(text) = folded {
                grams_to_insert.push((chunk_id, text));
            }
            inserted_chunks += 1;
        }

        if !grams_to_insert.is_empty() {
            let mut gram_stmt = tx.prepare("INSERT INTO grams (rowid, text) VALUES (?1, ?2)")?;
            for (chunk_id, text) in grams_to_insert {
                gram_stmt.execute(rusqlite::params![chunk_id, text])?;
            }
        }

        let mut link_set: BTreeSet<(i64, i64, i64)> = BTreeSet::new();
        {
            let mut unit_stmt = tx.prepare(
                "INSERT OR REPLACE INTO units (key, field, manifest) VALUES (?1, ?2, ?3)",
            )?;
            for (sha, field, digests) in &unit_digests {
                let key = blob_keys[sha];
                let mut ids_u32 = Vec::with_capacity(digests.len());
                for d in digests {
                    let cid = chunk_ids[d];
                    ids_u32.push(u32::try_from(cid).context("chunk id exceeds u32")?);
                    link_set.insert((cid, key, *field));
                }
                let manifest = manifest_to_bytes(&ids_u32);
                unit_stmt.execute(rusqlite::params![key, *field, manifest])?;
            }
        }

        {
            let mut link_stmt =
                tx.prepare("INSERT OR IGNORE INTO links (chunk, key, field) VALUES (?1, ?2, ?3)")?;
            for (chunk_id, key, field) in link_set {
                link_stmt.execute(rusqlite::params![chunk_id, key, field])?;
            }
        }

        tx.commit()?;
        Ok((inserted_blobs, inserted_chunks))
    }

    /// Read and decompress ordered chunk IDs (`ChunkReader::texts` parity).
    pub fn read_chunks(&self, chunk_ids: &[u64]) -> Result<Vec<Vec<u8>>> {
        if chunk_ids.is_empty() {
            return Ok(Vec::new());
        }
        let (_active, dicts) = self.load_dicts()?;
        let mut unique: Vec<i64> = Vec::new();
        let mut seen: HashSet<u64> = HashSet::new();
        for &id in chunk_ids {
            if seen.insert(id) {
                unique.push(i64::try_from(id).context("chunk id overflow")?);
            }
        }

        let mut by_id: HashMap<i64, Vec<u8>> = HashMap::with_capacity(unique.len());
        for part in unique.chunks(500) {
            let placeholders = vec!["?"; part.len()].join(", ");
            let sql = format!("SELECT id, dict_id, data FROM chunks WHERE id IN ({placeholders})");
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(part.iter()))?;
            while let Some(row) = rows.next()? {
                let id: i64 = row.get(0)?;
                let dict_id: i64 = row.get(1)?;
                let data: Vec<u8> = row.get(2)?;
                let dict = if dict_id > 0 {
                    Some(
                        dicts
                            .get(&dict_id)
                            .with_context(|| format!("missing chunk_dicts id {dict_id}"))?
                            .as_slice(),
                    )
                } else {
                    None
                };
                let plain = decompress_zstd(&data, dict)?;
                by_id.insert(id, plain);
            }
        }

        let mut out = Vec::with_capacity(chunk_ids.len());
        for &id in chunk_ids {
            let key = i64::try_from(id)?;
            let bytes = by_id
                .get(&key)
                .with_context(|| format!("missing chunk id {id} in requests-search.db"))?;
            out.push(bytes.clone());
        }
        Ok(out)
    }

    /// Look up the ordered chunk IDs for `(blob_sha, field)`.
    pub fn unit_chunk_ids(&self, sha: &[u8], field: i64) -> Result<Option<Vec<u32>>> {
        let manifest: Option<Vec<u8>> = self
            .conn
            .query_row(
                "SELECT u.manifest FROM blobs AS b JOIN units AS u ON u.key = b.key AND u.field = ?1 WHERE b.sha = ?2",
                rusqlite::params![field, sha],
                |r| r.get(0),
            )
            .ok();
        match manifest {
            None => Ok(None),
            Some(bytes) => Ok(Some(bytes_to_manifest(&bytes)?)),
        }
    }

    /// Run an FTS5 trigram search + byte verification across indexed blobs.
    pub fn search(&self, query: &str, limit: usize) -> Result<SearchResponse> {
        let plans = plan_terms(query);
        let vocab_terms: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM grams_vocab", [], |r| r.get(0))
            .unwrap_or(0);
        if plans.is_empty() {
            return Ok(SearchResponse {
                query: query.to_string(),
                terms: Vec::new(),
                hits: Vec::new(),
                chunks_tested: 0,
                chunks_matched: 0,
                vocab_terms,
            });
        }

        let (_active, dicts) = self.load_dicts()?;
        let mut chunks_tested = 0usize;
        let mut total_chunks_matched = 0usize;
        let mut term_blob_masks: Vec<HashMap<i64, i64>> = Vec::with_capacity(plans.len());

        for plan in &plans {
            let mut matched_chunks: Vec<i64> = Vec::new();
            if !plan.grams.is_empty() && plan.exact {
                let fts = fts_query(&plan.grams);
                let mut stmt = self
                    .conn
                    .prepare("SELECT rowid FROM grams WHERE grams MATCH ?1")?;
                let rows = stmt.query_map([&fts], |r| r.get::<_, i64>(0))?;
                for r in rows {
                    matched_chunks.push(r?);
                }
                chunks_tested +=
                    self.test_flagged_chunks(&dicts, &plan.probe, &mut matched_chunks)?;
            } else if !plan.grams.is_empty() {
                let fts = fts_query(&plan.grams);
                let mut stmt = self.conn.prepare(
                    "SELECT c.id, c.dict_id, c.data FROM grams AS g \
                     CROSS JOIN chunks AS c ON c.id = g.rowid WHERE g.grams MATCH ?1",
                )?;
                let mut rows = stmt.query([&fts])?;
                while let Some(row) = rows.next()? {
                    let cid: i64 = row.get(0)?;
                    let dict_id: i64 = row.get(1)?;
                    let data: Vec<u8> = row.get(2)?;
                    chunks_tested += 1;
                    if chunk_matches(&dicts, dict_id, &data, &plan.probe)? {
                        matched_chunks.push(cid);
                    }
                }
                chunks_tested +=
                    self.test_flagged_chunks(&dicts, &plan.probe, &mut matched_chunks)?;
            } else {
                let mut stmt = self.conn.prepare("SELECT id, dict_id, data FROM chunks")?;
                let mut rows = stmt.query([])?;
                while let Some(row) = rows.next()? {
                    let cid: i64 = row.get(0)?;
                    let dict_id: i64 = row.get(1)?;
                    let data: Vec<u8> = row.get(2)?;
                    chunks_tested += 1;
                    if chunk_matches(&dicts, dict_id, &data, &plan.probe)? {
                        matched_chunks.push(cid);
                    }
                }
            }

            matched_chunks.sort_unstable();
            matched_chunks.dedup();
            total_chunks_matched += matched_chunks.len();

            let mut masks: HashMap<i64, i64> = HashMap::new();
            for chunk_part in matched_chunks.chunks(500) {
                let placeholders = vec!["?"; chunk_part.len()].join(", ");
                let sql = format!("SELECT key, field FROM links WHERE chunk IN ({placeholders})");
                let mut stmt = self.conn.prepare(&sql)?;
                let mut rows = stmt.query(params_from_iter(chunk_part.iter()))?;
                while let Some(row) = rows.next()? {
                    let key: i64 = row.get(0)?;
                    let field: i64 = row.get(1)?;
                    let entry = masks.entry(key).or_insert(0);
                    *entry |= 1 << field;
                }
            }
            term_blob_masks.push(masks);
        }

        // Intersect matched blob keys across all query terms (within a blob)
        let mut common: HashMap<i64, i64> = HashMap::new();
        if let Some((first, rest)) = term_blob_masks.split_first() {
            for (&key, &mask) in first {
                let mut combined = mask;
                let mut all_present = true;
                for other in rest {
                    if let Some(&m) = other.get(&key) {
                        combined |= m;
                    } else {
                        all_present = false;
                        break;
                    }
                }
                if all_present {
                    common.insert(key, combined);
                }
            }
        }

        let mut keys: Vec<i64> = common.keys().copied().collect();
        keys.sort_unstable();
        if limit > 0 && keys.len() > limit {
            keys.truncate(limit);
        }

        let mut hits = Vec::with_capacity(keys.len());
        for part in keys.chunks(500) {
            let placeholders = vec!["?"; part.len()].join(", ");
            let sql = format!(
                "SELECT key, hex(sha), fields FROM blobs WHERE key IN ({placeholders}) ORDER BY key"
            );
            let mut stmt = self.conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(part.iter()))?;
            while let Some(row) = rows.next()? {
                let key: i64 = row.get(0)?;
                let sha_hex: String = row.get(1)?;
                let fields: i64 = row.get(2)?;
                hits.push(SearchHit {
                    blob_key: key,
                    sha: sha_hex.to_ascii_lowercase(),
                    fields,
                    matched_mask: common.get(&key).copied().unwrap_or(0),
                });
            }
        }

        Ok(SearchResponse {
            query: query.to_string(),
            terms: query.split_whitespace().map(ToString::to_string).collect(),
            hits,
            chunks_tested,
            chunks_matched: total_chunks_matched,
            vocab_terms,
        })
    }

    fn test_flagged_chunks(
        &self,
        dicts: &HashMap<i64, Vec<u8>>,
        probe: &[u8],
        out: &mut Vec<i64>,
    ) -> Result<usize> {
        let mut tested = 0usize;
        let mut stmt = self.conn.prepare(
            "SELECT id, dict_id, data FROM chunks INDEXED BY chunks_tested WHERE flags != 0",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let cid: i64 = row.get(0)?;
            let dict_id: i64 = row.get(1)?;
            let data: Vec<u8> = row.get(2)?;
            tested += 1;
            if chunk_matches(dicts, dict_id, &data, probe)? {
                out.push(cid);
            }
        }
        Ok(tested)
    }

    pub fn stats(&self) -> Result<SearchIndexStats> {
        let schema_version = search_schema_version(&self.conn)?;
        let count = |table: &str| -> i64 {
            self.conn
                .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
                .unwrap_or(0)
        };
        Ok(SearchIndexStats {
            path: self.path.to_string_lossy().into_owned(),
            schema_version,
            chunks: count("chunks"),
            chunk_dicts: count("chunk_dicts"),
            blobs: count("blobs"),
            units: count("units"),
            links: count("links"),
            vocab_terms: count("grams_vocab"),
            support: check_search_support(),
        })
    }
}

fn chunk_matches(
    dicts: &HashMap<i64, Vec<u8>>,
    dict_id: i64,
    data: &[u8],
    probe: &[u8],
) -> Result<bool> {
    let dict = if dict_id > 0 {
        Some(
            dicts
                .get(&dict_id)
                .with_context(|| format!("missing chunk_dicts id {dict_id}"))?
                .as_slice(),
        )
    } else {
        None
    };
    let plain = decompress_zstd(data, dict)?;
    let fold = probe.iter().any(|b| b.is_ascii_alphabetic());
    if fold {
        Ok(contains_bytes(&plain.to_ascii_lowercase(), probe))
    } else {
        Ok(contains_bytes(&plain, probe))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_supports_fts5_trigram_fts5vocab_and_unhex() {
        let support = check_search_support();
        assert!(
            support.supported,
            "unexpected search support failure: {support:?}"
        );
        assert!(support.fts5_trigram);
        assert!(support.fts5vocab);
        assert!(support.unhex);
    }

    #[test]
    fn search_index_roundtrip_and_trigram_query() {
        let dir =
            std::env::temp_dir().join(format!("mcc-sqlite-search-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let db_path = dir.join("requests.db");
        let mut store = RequestSearchStore::open_for_log(&db_path).expect("open search store");

        let raw1 = br#"{"i":"Inspect ProxyPool rotation in Rust crate mcc-sqlite"}"#;
        let raw2 = br#"{"o":"Verified SQLite FTS5 trigram case_sensitive 1 works"}"#;
        let u1 = extract_search_units(raw1).expect("u1");
        let u2 = extract_search_units(raw2).expect("u2");
        let (b_cnt, c_cnt) = store.add_blobs(&[u1.clone(), u2]).expect("add blobs");
        assert_eq!(b_cnt, 2);
        assert_eq!(c_cnt, 2);

        let res = store.search("proxypool mcc-sqlite", 10).expect("search");
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].fields, 1);
        assert!(res.vocab_terms > 0);

        let exact3 = store.search("fts", 10).expect("exact 3-char");
        assert_eq!(exact3.hits.len(), 1);
        assert_eq!(exact3.hits[0].fields, 2);

        let cids = store
            .unit_chunk_ids(&u1.sha, 0)
            .expect("unit chunk ids")
            .expect("present");
        let u64_ids: Vec<u64> = cids.iter().map(|&x| u64::from(x)).collect();
        let texts = store.read_chunks(&u64_ids).expect("read chunks");
        assert_eq!(
            texts.concat(),
            b"Inspect ProxyPool rotation in Rust crate mcc-sqlite"
        );

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunk_dictionary_trains_only_above_threshold() {
        let dir = std::env::temp_dir().join(format!(
            "mcc-sqlite-search-dict-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let db_path = dir.join("requests.db");
        let mut store = RequestSearchStore::open_for_log(&db_path).expect("open search store");

        let mut units = Vec::new();
        for i in 0..16 {
            let text = format!(
                "Chunk dictionary training text item #{i} with enough repeated words to train zstd. "
            )
            .repeat(6);
            let raw = serde_json::json!({"i": text}).to_string();
            units.push(extract_search_units(raw.as_bytes()).expect("units"));
        }
        store.add_blobs(&units).expect("add blobs");

        // Below 4096 chunks -> train_dictionary_if_due returns false
        assert!(!store.train_dictionary_if_due().expect("if_due"));
        // With threshold 12 -> trains once, then subsequent calls return false
        assert!(
            store
                .train_dictionary_with_min_samples(12)
                .expect("train with 12")
        );
        assert!(
            !store
                .train_dictionary_with_min_samples(12)
                .expect("already trained")
        );
        assert_eq!(store.stats().expect("stats").chunk_dicts, 1);

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
