//! Fast ASCII + Unicode NFC case folding for search keys and span-preserving highlight maps.
//!
//! Original filenames are preserved verbatim for display and filesystem actions.
//! Search keys are normalized to NFC + case-fold + NFC (re-normalizing after case
//! conversion guarantees decomposed lowercase outputs such as `J` + U+030C compose
//! to match precomposed `ǰ`). Common case-folding equivalents (`ς` -> `σ`, `ß`/`ẞ` -> `ss`)
//! are handled consistently.
//!
//! Case-sensitive (`case:`) queries normalize both needle and haystack to NFC while
//! preserving case, so macOS APFS NFD filenames (`Cafe\u{0301}`) match NFC input (`Café`)
//! without conflating `e` and `é`.

use std::borrow::Cow;

use unicode_normalization::char::{canonical_combining_class, compose};
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

/// Format/folding version stored in `GLT1` headers so future Unicode updates can trigger rebuilds.
pub const FOLD_VERSION: u16 = 2;

/// Fold UTF-8 bytes into `out` (case-folded + NFC).
/// Returns `true` if `out` is byte-for-byte identical to `raw` (so raw doesn't need separate storage).
#[inline]
pub fn fold_into(raw: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    if raw.is_ascii() {
        let mut changed = false;
        out.reserve(raw.len());
        for &b in raw {
            let lb = b.to_ascii_lowercase();
            changed |= lb != b;
            out.push(lb);
        }
        return !changed;
    }

    let s = String::from_utf8_lossy(raw);
    let mut lowered = String::with_capacity(s.len() + 8);
    let push_folded = |ch: char, dst: &mut String| match ch {
        // Greek final sigma and German sharp-s case folding
        'ς' => dst.push('σ'),
        'ß' | 'ẞ' => dst.push_str("ss"),
        _ => {
            for lc in ch.to_lowercase() {
                if lc == 'ς' {
                    dst.push('σ');
                } else {
                    dst.push(lc);
                }
            }
        }
    };

    if matches!(is_nfc_quick(s.chars()), IsNormalized::Yes) {
        for ch in s.chars() {
            push_folded(ch, &mut lowered);
        }
    } else {
        for ch in s.nfc() {
            push_folded(ch, &mut lowered);
        }
    }

    // Re-normalize to NFC after case folding (e.g. 'J' + U+030C -> 'j' + U+030C -> U+01F0 'ǰ').
    if matches!(is_nfc_quick(lowered.chars()), IsNormalized::Yes) {
        out.extend_from_slice(lowered.as_bytes());
    } else {
        for ch in lowered.nfc() {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }

    out.as_slice() == raw
}

/// Convenience helper returning an owned folded `Vec<u8>`.
pub fn fold_bytes(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    fold_into(raw, &mut out);
    out
}

/// Normalize UTF-8 bytes to NFC while preserving case (used by `case:` queries on macOS APFS).
#[inline]
pub fn nfc_preserve_case<'a>(raw: &'a [u8]) -> Cow<'a, [u8]> {
    if raw.is_ascii() {
        return Cow::Borrowed(raw);
    }
    if let Ok(s) = std::str::from_utf8(raw) {
        if matches!(is_nfc_quick(s.chars()), IsNormalized::Yes) {
            return Cow::Borrowed(raw);
        }
        let nfc: String = s.nfc().collect();
        return Cow::Owned(nfc.into_bytes());
    }
    let s = String::from_utf8_lossy(raw);
    let nfc: String = s.nfc().collect();
    Cow::Owned(nfc.into_bytes())
}

/// True if `next_ch` can canonically compose with the preceding character in NFC
/// (non-zero Unicode CCC, ANY canonical composition pair like Bengali U+09C7+U+09BE,
/// or Hangul Jamo L+V / LV+T composition).
#[inline]
fn continues_nfc_cluster(prev: char, next_ch: char) -> bool {
    if canonical_combining_class(next_ch) != 0 || compose(prev, next_ch).is_some() {
        return true;
    }
    // Hangul L + V or LV + T composition (Korean NFD on APFS!)
    let p = prev as u32;
    let n = next_ch as u32;
    let is_hangul_l = (0x1100..=0x1112).contains(&p);
    let is_hangul_v = (0x1161..=0x1175).contains(&n);
    let is_hangul_lv = (0xAC00..=0xD7A3).contains(&p) && (p - 0xAC00) % 28 == 0;
    let is_hangul_t = (0x11A8..=0x11C2).contains(&n);
    (is_hangul_l && is_hangul_v)
        || ((0x1161..=0x1175).contains(&p) && is_hangul_t)
        || (is_hangul_lv && is_hangul_t)
}

/// Fold a UTF-8 string and map EVERY folded byte `i` to its inclusive-exclusive raw byte
/// span `(raw_start, raw_end)` in `raw`.
///
/// Using per-byte `(start, end)` spans guarantees partial matches inside expansions
/// (e.g., `stras` in `Straße` -> highlights `Straß`, `i` in `İ` -> highlights `İ`,
/// `가` in NFD `\u{1100}\u{1161}` -> highlights the full decomposed syllable).
pub fn fold_with_span_map(raw: &str) -> (String, Vec<(usize, usize)>) {
    if raw.is_ascii() {
        let mut folded = String::with_capacity(raw.len());
        let mut spans = Vec::with_capacity(raw.len());
        for (i, b) in raw.bytes().enumerate() {
            folded.push(b.to_ascii_lowercase() as char);
            spans.push((i, i + 1));
        }
        return (folded, spans);
    }

    let mut folded = String::with_capacity(raw.len() + 8);
    let mut spans = Vec::with_capacity(raw.len() + 8);
    let mut chars = raw.char_indices().peekable();
    let mut cluster_raw = String::new();
    let mut cluster_folded = Vec::new();

    while let Some((start_byte, ch)) = chars.next() {
        cluster_raw.clear();
        cluster_raw.push(ch);
        let mut prev_ch = ch;
        let mut end_byte = start_byte + ch.len_utf8();

        while let Some(&(next_byte, next_ch)) = chars.peek() {
            if continues_nfc_cluster(prev_ch, next_ch) {
                cluster_raw.push(next_ch);
                prev_ch = next_ch;
                end_byte = next_byte + next_ch.len_utf8();
                chars.next();
            } else {
                break;
            }
        }

        fold_into(cluster_raw.as_bytes(), &mut cluster_folded);
        if let Ok(cf_str) = std::str::from_utf8(&cluster_folded) {
            for _ in cf_str.bytes() {
                spans.push((start_byte, end_byte));
            }
            folded.push_str(cf_str);
        }
    }
    (folded, spans)
}

/// Normalize a UTF-8 string to NFC (case-preserving) with per-byte `(raw_start, raw_end)` spans
/// for accurate `case:` highlights on APFS NFD filenames.
pub fn nfc_with_span_map(raw: &str) -> (String, Vec<(usize, usize)>) {
    if raw.is_ascii() {
        let spans = (0..raw.len()).map(|i| (i, i + 1)).collect();
        return (raw.to_string(), spans);
    }

    let mut out = String::with_capacity(raw.len());
    let mut spans = Vec::with_capacity(raw.len());
    let mut chars = raw.char_indices().peekable();
    let mut cluster_raw = String::new();

    while let Some((start_byte, ch)) = chars.next() {
        cluster_raw.clear();
        cluster_raw.push(ch);
        let mut prev_ch = ch;
        let mut end_byte = start_byte + ch.len_utf8();

        while let Some(&(next_byte, next_ch)) = chars.peek() {
            if continues_nfc_cluster(prev_ch, next_ch) {
                cluster_raw.push(next_ch);
                prev_ch = next_ch;
                end_byte = next_byte + next_ch.len_utf8();
                chars.next();
            } else {
                break;
            }
        }

        let nfc_cluster: String = cluster_raw.nfc().collect();
        for _ in nfc_cluster.bytes() {
            spans.push((start_byte, end_byte));
        }
        out.push_str(&nfc_cluster);
    }
    (out, spans)
}

/// Convert a UTF-8 byte offset in `s` to a UTF-16 code-unit offset (for JS / NSString / Swift).
#[inline]
pub fn utf8_byte_to_utf16_offset(s: &str, byte_offset: usize) -> u32 {
    let clamped = byte_offset.min(s.len());
    let mut end = clamped;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].encode_utf16().count() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_folding_identity_flag() {
        let mut buf = Vec::new();
        assert!(fold_into(b"readme.md", &mut buf));
        assert_eq!(buf, b"readme.md");

        assert!(!fold_into(b"AOUReadmeWnd.nib", &mut buf));
        assert_eq!(buf, b"aoureadmewnd.nib");
    }

    #[test]
    fn apfs_nfd_and_nfc_fold_identically() {
        let nfc = "Caf\u{00E9}".as_bytes();
        let nfd = "Cafe\u{0301}".as_bytes();
        assert_eq!(fold_bytes(nfc), fold_bytes(nfd));
        assert_eq!(fold_bytes(nfc), "caf\u{00E9}".as_bytes());
    }

    #[test]
    fn nfc_after_lowercase_composes_caron_j() {
        let upper_decomposed = "J\u{030C}".as_bytes();
        let lower_precomposed = "\u{01F0}".as_bytes();
        assert_eq!(fold_bytes(upper_decomposed), fold_bytes(lower_precomposed));
        assert_eq!(fold_bytes(upper_decomposed), lower_precomposed);
    }

    #[test]
    fn sharp_s_and_final_sigma_fold() {
        assert_eq!(fold_bytes("Straße".as_bytes()), fold_bytes("STRASSE".as_bytes()));
        assert_eq!(fold_bytes("όρος".as_bytes()), fold_bytes("ΌΡΟΣ".as_bytes()));
    }

    #[test]
    fn span_map_handles_expansions_hangul_dotted_i_and_arabic() {
        // 1. Partial match inside expansion: `stras` in `Straße` highlights `Straß`!
        let raw = "Straße";
        let (folded, spans) = fold_with_span_map(raw);
        assert_eq!(folded, "strasse");
        let fs = folded.find("stras").unwrap();
        let fe = fs + "stras".len();
        assert_eq!(&raw[spans[fs].0..spans[fe - 1].1], "Straß");

        // 2. Dotted capital I (`İ`) matched by `i` highlights `İ`!
        let raw_i = "İstanbul";
        let (f_i, sp_i) = fold_with_span_map(raw_i);
        assert_eq!(f_i.as_bytes()[0], b'i');
        assert_eq!(&raw_i[sp_i[0].0..sp_i[0].1], "İ");

        // 3. Decomposed Hangul (APFS NFD `ᄀ` + `ᅡ`) matched by precomposed `가`!
        let raw_ko = "\u{1100}\u{1161}.txt";
        let (f_ko, sp_ko) = fold_with_span_map(raw_ko);
        let ko_needle = "가";
        let ks = f_ko.find(ko_needle).unwrap();
        let ke = ks + ko_needle.len();
        assert_eq!(&raw_ko[sp_ko[ks].0..sp_ko[ke - 1].1], "\u{1100}\u{1161}");

        // 4. Arabic alef + maddah (`\u{0627}\u{0653}`) -> precomposed `آ` (`\u{0622}`)
        let raw_ar = "\u{0627}\u{0653}";
        let (f_ar, sp_ar) = fold_with_span_map(raw_ar);
        assert_eq!(f_ar, "\u{0622}");
        assert_eq!(&raw_ar[sp_ar[0].0..sp_ar[f_ar.len() - 1].1], raw_ar);

        // 5. Bengali canonical composition pair (`\u{09C7}\u{09BE}` -> `\u{09CB}`)
        let raw_bn = "\u{09C7}\u{09BE}";
        let (f_bn, sp_bn) = fold_with_span_map(raw_bn);
        assert_eq!(f_bn, "\u{09CB}");
        assert_eq!(&raw_bn[sp_bn[0].0..sp_bn[f_bn.len() - 1].1], raw_bn);
    }
}
