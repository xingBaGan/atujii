/// Returns true if `c` belongs to CJK / Kana / Hangul scripts that do not separate words by spaces.
fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF   // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0x20000..=0x2A6DF // CJK Extension B
    )
}

/// Normalizes text for indexing into SQLite FTS5 (`unicode61`) so both English words
/// and arbitrary-length CJK substrings/phrases match reliably without external dictionaries.
///
/// CJK characters are separated by spaces (`"赛博朋克"` -> `"赛 博 朋 克"`), while Latin/ASCII
/// tokens remain intact (`"cyberpunk_mech.fbx"`).
pub fn prepare_fts_document(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 32);
    let mut last_was_space = true;

    for ch in input.chars() {
        if is_cjk_char(ch) {
            if !last_was_space {
                out.push(' ');
            }
            out.push(ch);
            out.push(' ');
            last_was_space = true;
        } else if ch.is_whitespace() {
            if !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
        } else {
            out.push(ch);
            last_was_space = false;
        }
    }

    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Converts a raw user / AI Agent query string into a safe SQLite FTS5 `MATCH` expression.
///
/// - Contiguous CJK runs become exact ordered phrase queries (`"赛博朋克"` -> `"\"赛 博 朋 克\""`),
///   preventing reversed-character false positives while matching any 1..N char Chinese/Japanese/Korean phrase.
/// - Latin/numeric terms are safely double-quoted (supporting trailing `*` prefix matching).
/// - Punctuation and raw FTS5 syntax characters cannot cause SQLite parse errors.
pub fn build_fts_match_query(raw_query: &str) -> Option<String> {
    let mut clauses: Vec<String> = Vec::new();
    let chars: Vec<char> = raw_query.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        if is_cjk_char(ch) {
            let mut cjk_chars = Vec::new();
            while i < chars.len() && is_cjk_char(chars[i]) {
                cjk_chars.push(chars[i]);
                i += 1;
            }
            let phrase: String = cjk_chars
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(" ");
            clauses.push(format!("\"{phrase}\""));
        } else if ch.is_alphanumeric() || ch == '_' {
            let mut token = String::new();
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                token.push(chars[i]);
                i += 1;
            }
            let has_prefix_star = i < chars.len() && chars[i] == '*';
            if has_prefix_star {
                i += 1;
                clauses.push(format!("\"{token}\"*"));
            } else {
                clauses.push(format!("\"{token}\""));
            }
        } else {
            // Skip punctuation / separators safely
            i += 1;
        }
    }

    if clauses.is_empty() {
        None
    } else {
        Some(clauses.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepares_mixed_cjk_and_english_text() {
        let doc = prepare_fts_document("赛博朋克雨夜 cyberpunk_mech.fbx 4K");
        assert_eq!(doc, "赛 博 朋 克 雨 夜 cyberpunk_mech.fbx 4K");
    }

    #[test]
    fn builds_safe_fts_queries_for_cjk_english_and_punctuation() {
        assert_eq!(
            build_fts_match_query("赛博朋克 雨夜").as_deref(),
            Some("\"赛 博 朋 克\" \"雨 夜\"")
        );
        assert_eq!(
            build_fts_match_query("cyber* 机甲").as_deref(),
            Some("\"cyber\"* \"机 甲\"")
        );
        assert_eq!(
            build_fts_match_query("foo:bar (baz) -\"test\"").as_deref(),
            Some("\"foo\" \"bar\" \"baz\" \"test\"")
        );
        assert_eq!(build_fts_match_query("   !!!  "), None);
    }
}
