//! Pure-Rust ISO/IEC 18004 QR Code Version 1..10 Error Correction Level L SVG generator.
//!
//! Produces byte-for-byte identical matrices and SVG output to
//! `my_claude_code.runtime.remote.qr`.

use anyhow::{Result, bail};

/// `(total_codewords, ec_per_block, blocks_g1, data_g1, blocks_g2, data_g2)` for QR Version 1..=10 EC-L.
const VERSION_L_PARAMS: [(usize, usize, usize, usize, usize, usize); 10] = [
    (26, 7, 1, 19, 0, 0),
    (44, 10, 1, 34, 0, 0),
    (70, 15, 1, 55, 0, 0),
    (100, 20, 1, 80, 0, 0),
    (134, 26, 1, 108, 0, 0),
    (172, 18, 2, 68, 0, 0),
    (196, 20, 2, 78, 0, 0),
    (242, 24, 2, 97, 0, 0),
    (292, 30, 2, 116, 0, 0),
    (346, 18, 2, 68, 2, 69),
];

const ALIGNMENT_POSITIONS: [&[usize]; 10] = [
    &[],
    &[6, 18],
    &[6, 22],
    &[6, 26],
    &[6, 30],
    &[6, 34],
    &[6, 22, 38],
    &[6, 24, 42],
    &[6, 26, 46],
    &[6, 28, 50],
];

struct GfTables {
    exp: [u8; 512],
    log: [u8; 256],
}

fn build_gf_tables() -> GfTables {
    let mut exp = [0u8; 512];
    let mut log = [0u8; 256];
    let mut x: u16 = 1;
    for (i, slot) in exp.iter_mut().enumerate().take(255) {
        *slot = x as u8;
        log[x as usize] = i as u8;
        x <<= 1;
        if (x & 0x100) != 0 {
            x ^= 0x11D;
        }
    }
    for i in 255..512usize {
        exp[i] = exp[i - 255];
    }
    GfTables { exp, log }
}

fn gf_mul(gf: &GfTables, a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        return 0;
    }
    gf.exp[usize::from(gf.log[usize::from(a)]) + usize::from(gf.log[usize::from(b)])]
}

fn rs_generator_poly(gf: &GfTables, degree: usize) -> Vec<u8> {
    let mut poly = vec![1u8];
    for i in 0..degree {
        let factor = [1u8, gf.exp[i]];
        let mut nxt = vec![0u8; poly.len() + 1];
        for (idx_a, &coeff_a) in poly.iter().enumerate() {
            for (idx_b, &coeff_b) in factor.iter().enumerate() {
                nxt[idx_a + idx_b] ^= gf_mul(gf, coeff_a, coeff_b);
            }
        }
        poly = nxt;
    }
    poly
}

fn rs_remainder(gf: &GfTables, data: &[u8], ec_len: usize) -> Vec<u8> {
    let gen_poly = rs_generator_poly(gf, ec_len);
    let mut buf = Vec::with_capacity(data.len() + ec_len);
    buf.extend_from_slice(data);
    buf.resize(data.len() + ec_len, 0);
    for i in 0..data.len() {
        let coef = buf[i];
        if coef != 0 {
            for (j, &g) in gen_poly.iter().enumerate() {
                buf[i + j] ^= gf_mul(gf, g, coef);
            }
        }
    }
    buf[data.len()..].to_vec()
}

/// Chooses the smallest QR Version `1..=10` (EC-L, byte mode) that fits `payload_len` bytes.
pub fn choose_version(payload_len: usize) -> Result<u8> {
    for (idx, &(_total, _ec, b1, d1, b2, d2)) in VERSION_L_PARAMS.iter().enumerate() {
        let version = (idx + 1) as u8;
        let total_data = b1 * d1 + b2 * d2;
        let cc_bits = if version <= 9 { 8 } else { 16 };
        let header_bits = 4 + cc_bits;
        let capacity_bytes = (total_data * 8 - header_bits) / 8;
        if payload_len <= capacity_bytes {
            return Ok(version);
        }
    }
    bail!("URL is too long for QR Version 1..10 byte encoding")
}

fn push_bits(bits: &mut Vec<u8>, val: usize, width: usize) {
    for shift in (0..width).rev() {
        bits.push(((val >> shift) & 1) as u8);
    }
}

fn encode_data_codewords(payload: &[u8], version: u8) -> Vec<u8> {
    let (_total, _ec, b1, d1, b2, d2) = VERSION_L_PARAMS[usize::from(version - 1)];
    let total_data = b1 * d1 + b2 * d2;
    let mut bits: Vec<u8> = Vec::with_capacity(total_data * 8);

    push_bits(&mut bits, 0b0100, 4); // Byte mode
    push_bits(&mut bits, payload.len(), if version <= 9 { 8 } else { 16 });
    for &byte in payload {
        push_bits(&mut bits, usize::from(byte), 8);
    }

    let max_bits = total_data * 8;
    let terminator = 4usize.min(max_bits - bits.len());
    bits.resize(bits.len() + terminator, 0);
    while bits.len() % 8 != 0 {
        bits.push(0);
    }

    let mut codewords = Vec::with_capacity(total_data);
    for chunk in bits.chunks_exact(8) {
        let mut cw = 0u8;
        for (j, &bit) in chunk.iter().enumerate() {
            cw |= bit << (7 - j);
        }
        codewords.push(cw);
    }

    const PAD_BYTES: [u8; 2] = [0xEC, 0x11];
    let mut pad_idx = 0usize;
    while codewords.len() < total_data {
        codewords.push(PAD_BYTES[pad_idx % 2]);
        pad_idx += 1;
    }
    codewords
}

fn interleave_blocks(gf: &GfTables, data_cw: &[u8], version: u8) -> Vec<u8> {
    let (_total, ec_len, b1, d1, b2, d2) = VERSION_L_PARAMS[usize::from(version - 1)];
    let mut blocks: Vec<&[u8]> = Vec::with_capacity(b1 + b2);
    let mut ec_blocks: Vec<Vec<u8>> = Vec::with_capacity(b1 + b2);
    let mut pos = 0usize;
    for (count, size) in [(b1, d1), (b2, d2)] {
        for _ in 0..count {
            let blk = &data_cw[pos..pos + size];
            pos += size;
            blocks.push(blk);
            ec_blocks.push(rs_remainder(gf, blk, ec_len));
        }
    }

    let mut result = Vec::with_capacity(data_cw.len() + (b1 + b2) * ec_len);
    let max_data = blocks.iter().map(|b| b.len()).max().unwrap_or(0);
    for i in 0..max_data {
        for blk in &blocks {
            if i < blk.len() {
                result.push(blk[i]);
            }
        }
    }
    for i in 0..ec_len {
        for ec in &ec_blocks {
            result.push(ec[i]);
        }
    }
    result
}

fn bch_format_bits(mask_id: u8) -> u16 {
    // Level L indicator = 01
    let data = (0b01u16 << 3) | u16::from(mask_id);
    let mut rem = data << 10;
    let gen_poly = 0b101_0011_0111u16;
    for bit in (10..=14).rev() {
        if (rem & (1 << bit)) != 0 {
            rem ^= gen_poly << (bit - 10);
        }
    }
    ((data << 10) | rem) ^ 0b101_0100_0001_0010u16
}

fn bch_version_bits(version: u8) -> u32 {
    let v = u32::from(version);
    let mut rem = v << 12;
    let gen_poly = 0b1_1111_0010_0101u32;
    for bit in (12..=17).rev() {
        if (rem & (1 << bit)) != 0 {
            rem ^= gen_poly << (bit - 12);
        }
    }
    (v << 12) | rem
}

fn build_base_matrix(version: u8) -> (Vec<Vec<bool>>, Vec<Vec<bool>>) {
    let size = 17 + 4 * usize::from(version);
    let mut grid = vec![vec![false; size]; size];
    let mut reserved = vec![vec![false; size]; size];

    let set_fn =
        |grid: &mut [Vec<bool>], reserved: &mut [Vec<bool>], r: isize, c: isize, val: bool| {
            if r >= 0 && c >= 0 {
                let ru = r as usize;
                let cu = c as usize;
                if ru < size && cu < size {
                    grid[ru][cu] = val;
                    reserved[ru][cu] = true;
                }
            }
        };

    let place_finder =
        |grid: &mut [Vec<bool>], reserved: &mut [Vec<bool>], top: isize, left: isize| {
            for dr in -1..=7isize {
                for dc in -1..=7isize {
                    let r = top + dr;
                    let c = left + dc;
                    if r < 0 || c < 0 || r >= size as isize || c >= size as isize {
                        continue;
                    }
                    let dark = if dr == -1 || dr == 7 || dc == -1 || dc == 7 {
                        false
                    } else {
                        dr == 0
                            || dr == 6
                            || dc == 0
                            || dc == 6
                            || ((2..=4).contains(&dr) && (2..=4).contains(&dc))
                    };
                    set_fn(grid, reserved, r, c, dark);
                }
            }
        };

    let s = size as isize;
    place_finder(&mut grid, &mut reserved, 0, 0);
    place_finder(&mut grid, &mut reserved, 0, s - 7);
    place_finder(&mut grid, &mut reserved, s - 7, 0);

    let centers = ALIGNMENT_POSITIONS[usize::from(version - 1)];
    for &r0 in centers {
        for &c0 in centers {
            if reserved[r0][c0] {
                continue;
            }
            for dr in -2..=2isize {
                for dc in -2..=2isize {
                    let dark = dr.abs().max(dc.abs()) != 1;
                    set_fn(
                        &mut grid,
                        &mut reserved,
                        r0 as isize + dr,
                        c0 as isize + dc,
                        dark,
                    );
                }
            }
        }
    }

    for i in 8..(size - 8) {
        let val = i % 2 == 0;
        if !reserved[6][i] {
            set_fn(&mut grid, &mut reserved, 6, i as isize, val);
        }
        if !reserved[i][6] {
            set_fn(&mut grid, &mut reserved, i as isize, 6, val);
        }
    }

    // Dark module
    set_fn(
        &mut grid,
        &mut reserved,
        4 * isize::from(version) + 9,
        8,
        true,
    );

    // Reserve format info strips
    for i in 0..9 {
        if !reserved[8][i] {
            reserved[8][i] = true;
            grid[8][i] = false;
        }
        if !reserved[i][8] {
            reserved[i][8] = true;
            grid[i][8] = false;
        }
    }
    for i in 0..8 {
        reserved[8][size - 1 - i] = true;
        grid[8][size - 1 - i] = false;
    }
    for i in 0..7 {
        reserved[size - 1 - i][8] = true;
        grid[size - 1 - i][8] = false;
    }

    if version >= 7 {
        let vbits = bch_version_bits(version);
        for i in 0..18usize {
            let bit = ((vbits >> i) & 1) != 0;
            let r = i / 3;
            let c = size - 11 + (i % 3);
            set_fn(&mut grid, &mut reserved, r as isize, c as isize, bit);
            set_fn(&mut grid, &mut reserved, c as isize, r as isize, bit);
        }
    }

    (grid, reserved)
}

fn place_codewords(grid: &mut [Vec<bool>], reserved: &[Vec<bool>], codewords: &[u8]) {
    let size = grid.len();
    let mut bits = Vec::with_capacity(codewords.len() * 8);
    for &cw in codewords {
        for shift in (0..8).rev() {
            bits.push(((cw >> shift) & 1) != 0);
        }
    }

    let mut idx = 0usize;
    let mut col = (size - 1) as isize;
    let mut upward = true;
    while col > 0 {
        if col == 6 {
            col -= 1;
        }
        let rows: Box<dyn Iterator<Item = usize>> = if upward {
            Box::new((0..size).rev())
        } else {
            Box::new(0..size)
        };
        for r in rows {
            for dc in [0isize, -1isize] {
                let c = (col + dc) as usize;
                if !reserved[r][c] {
                    grid[r][c] = if idx < bits.len() { bits[idx] } else { false };
                    idx += 1;
                }
            }
        }
        col -= 2;
        upward = !upward;
    }
}

fn mask_condition(mask_id: u8, r: usize, c: usize) -> bool {
    match mask_id {
        0 => (r + c) % 2 == 0,
        1 => r % 2 == 0,
        2 => c % 3 == 0,
        3 => (r + c) % 3 == 0,
        4 => (r / 2 + c / 3) % 2 == 0,
        5 => ((r * c) % 2) + ((r * c) % 3) == 0,
        6 => (((r * c) % 2) + ((r * c) % 3)) % 2 == 0,
        _ => (((r + c) % 2) + ((r * c) % 3)) % 2 == 0,
    }
}

fn apply_format(matrix: &mut [Vec<bool>], mask_id: u8) {
    let size = matrix.len();
    let fmt = bch_format_bits(mask_id);
    for i in 0..15usize {
        let bit = ((fmt >> i) & 1) != 0;
        // Vertical + corner
        if i < 6 {
            matrix[i][8] = bit;
        } else if i < 8 {
            matrix[i + 1][8] = bit;
        } else {
            matrix[size - 15 + i][8] = bit;
        }
        // Horizontal
        if i < 8 {
            matrix[8][size - 1 - i] = bit;
        } else if i < 9 {
            matrix[8][7] = bit;
        } else {
            matrix[8][14 - i] = bit;
        }
    }
}

fn penalty_score(matrix: &[Vec<bool>]) -> usize {
    let size = matrix.len();
    let mut score = 0usize;

    // N1: runs of >= 5 same colour
    for line in matrix {
        let mut run = 1usize;
        for i in 1..size {
            if line[i] == line[i - 1] {
                run += 1;
            } else {
                if run >= 5 {
                    score += 3 + (run - 5);
                }
                run = 1;
            }
        }
        if run >= 5 {
            score += 3 + (run - 5);
        }
    }
    for c in 0..size {
        let mut run = 1usize;
        let mut prev = matrix[0][c];
        for row in matrix.iter().skip(1) {
            let cur = row[c];
            if cur == prev {
                run += 1;
            } else {
                if run >= 5 {
                    score += 3 + (run - 5);
                }
                run = 1;
            }
            prev = cur;
        }
        if run >= 5 {
            score += 3 + (run - 5);
        }
    }

    // N2: 2x2 blocks
    for r in 0..(size - 1) {
        for c in 0..(size - 1) {
            let v = matrix[r][c];
            if matrix[r][c + 1] == v && matrix[r + 1][c] == v && matrix[r + 1][c + 1] == v {
                score += 3;
            }
        }
    }

    // N3: finder-like patterns
    const P1: [bool; 11] = [
        true, false, true, true, true, false, true, false, false, false, false,
    ];
    const P2: [bool; 11] = [
        false, false, false, false, true, false, true, true, true, false, true,
    ];
    for row in matrix {
        for c in 0..(size - 10) {
            let sl = &row[c..c + 11];
            if sl == P1 || sl == P2 {
                score += 40;
            }
        }
    }
    for c in 0..size {
        for window in matrix.windows(11) {
            let mut sl = [false; 11];
            for (k, row) in window.iter().enumerate() {
                sl[k] = row[c];
            }
            if sl == P1 || sl == P2 {
                score += 40;
            }
        }
    }

    // N4: dark ratio
    let dark: usize = matrix
        .iter()
        .flat_map(|row| row.iter())
        .filter(|&&cell| cell)
        .count();
    let pct = (dark * 100) / (size * size);
    let prev5 = (pct - (pct % 5)).abs_diff(50) / 5;
    let next5 = (pct + (5 - (pct % 5))).abs_diff(50) / 5;
    score += prev5.min(next5) * 10;
    score
}

/// Encodes `text` into `(version, matrix)` where `matrix[r][c] == true` represents a dark module.
pub fn encode_qr_with_version(text: &str) -> Result<(u8, Vec<Vec<bool>>)> {
    let payload = text.as_bytes();
    let version = choose_version(payload.len())?;
    let gf = build_gf_tables();
    let data_cw = encode_data_codewords(payload, version);
    let stream = interleave_blocks(&gf, &data_cw, version);
    let (mut base, reserved) = build_base_matrix(version);
    place_codewords(&mut base, &reserved, &stream);

    let size = base.len();
    let mut best_score: Option<usize> = None;
    let mut best_matrix: Option<Vec<Vec<bool>>> = None;
    for mask_id in 0..8u8 {
        let mut cand = Vec::with_capacity(size);
        for r in 0..size {
            let mut row = Vec::with_capacity(size);
            for c in 0..size {
                let dark = base[r][c] ^ (!reserved[r][c] && mask_condition(mask_id, r, c));
                row.push(dark);
            }
            cand.push(row);
        }
        apply_format(&mut cand, mask_id);
        let score = penalty_score(&cand);
        if best_score.is_none_or(|best| score < best) {
            best_score = Some(score);
            best_matrix = Some(cand);
        }
    }
    let matrix = best_matrix.ok_or_else(|| anyhow::anyhow!("failed to encode QR matrix"))?;
    Ok((version, matrix))
}

/// Encodes `text` into a square boolean QR module matrix (`true` = dark).
pub fn encode_qr_matrix(text: &str) -> Result<Vec<Vec<bool>>> {
    let (_version, matrix) = encode_qr_with_version(text)?;
    Ok(matrix)
}

fn html_escape_quote(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Metadata + rendered SVG returned by `render_qr_svg_info`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QrSvgOutput {
    pub version: u8,
    pub module_count: usize,
    pub total_px: usize,
    pub svg: String,
}

/// Renders `text` as a self-contained SVG QR code plus dimensions and version metadata.
pub fn render_qr_svg_info(text: &str, quiet_zone: usize, module_px: usize) -> Result<QrSvgOutput> {
    let (version, matrix) = encode_qr_with_version(text)?;
    let size = matrix.len();
    let total = (size + quiet_zone * 2) * module_px;
    let mut d = String::new();
    for (r, row) in matrix.iter().enumerate() {
        for (c, &dark) in row.iter().enumerate() {
            if dark {
                let x = (c + quiet_zone) * module_px;
                let y = (r + quiet_zone) * module_px;
                d.push_str(&format!("M{x},{y}h{module_px}v{module_px}h-{module_px}z"));
            }
        }
    }
    let label = html_escape_quote(&format!("Pairing QR code for {text}"));
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {total} {total}\" \
width=\"{total}\" height=\"{total}\" role=\"img\" aria-label=\"{label}\" \
shape-rendering=\"crispEdges\">\
<rect width=\"{total}\" height=\"{total}\" fill=\"#ffffff\"/>\
<path d=\"{d}\" fill=\"#0f172a\"/>\
</svg>"
    );
    Ok(QrSvgOutput {
        version,
        module_count: size,
        total_px: total,
        svg,
    })
}

/// Renders `text` as a self-contained SVG QR code string using default margins (`quiet_zone=4`, `module_px=6`).
pub fn render_qr_svg(text: &str) -> Result<String> {
    Ok(render_qr_svg_info(text, 4, 6)?.svg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qr_versions_and_svg_structure_hold() {
        let out_v1 = render_qr_svg_info("hello", 4, 6).expect("v1 qr");
        assert_eq!(out_v1.version, 1);
        assert_eq!(out_v1.module_count, 21);
        assert_eq!(out_v1.total_px, (21 + 8) * 6);
        assert!(out_v1.svg.starts_with("<svg "));
        assert!(out_v1.svg.ends_with("</svg>"));

        let long_url = format!(
            "https://very-long-tunnel-subdomain.trycloudflare.com/rc?pair={}",
            "x".repeat(200)
        );
        let out_v10 = render_qr_svg_info(&long_url, 4, 6).expect("v10 qr");
        assert_eq!(out_v10.version, 10);
        assert_eq!(out_v10.module_count, 57);
    }

    #[test]
    fn qr_escapes_aria_label_identically_to_python() {
        let svg = render_qr_svg("http://a&b<c>'d\"e").expect("escaped qr");
        assert!(
            svg.contains(
                "aria-label=\"Pairing QR code for http://a&amp;b&lt;c&gt;&#x27;d&quot;e\""
            )
        );
    }

    #[test]
    fn qr_rejects_oversized_payload() {
        let huge = "a".repeat(300);
        assert!(render_qr_svg(&huge).is_err());
    }
}
