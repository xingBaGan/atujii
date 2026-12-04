use std::collections::HashMap;

/// Hybrid search hit fused from lexical (FTS5) and semantic (`VectorStore`) rankings.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedHit {
    pub asset_id: String,
    pub rrf_score: f64,
    pub lexical_rank: Option<usize>,
    pub vector_rank: Option<usize>,
}

/// Reciprocal Rank Fusion (RRF) combining ranked asset IDs from multiple retrieval channels.
///
/// Standard constant `k = 60.0` balances top-ranked lexical exact matches with semantic vector recall.
pub fn rrf_fuse(
    lexical_asset_ids: &[String],
    vector_asset_ids: &[String],
    k: f64,
    limit: usize,
) -> Vec<FusedHit> {
    let mut map: HashMap<String, FusedHit> = HashMap::new();

    for (idx, asset_id) in lexical_asset_ids.iter().enumerate() {
        let rank = idx + 1;
        let entry = map.entry(asset_id.clone()).or_insert_with(|| FusedHit {
            asset_id: asset_id.clone(),
            rrf_score: 0.0,
            lexical_rank: None,
            vector_rank: None,
        });
        if entry.lexical_rank.is_none() {
            entry.lexical_rank = Some(rank);
            entry.rrf_score += 1.0 / (k + rank as f64);
        }
    }

    for (idx, asset_id) in vector_asset_ids.iter().enumerate() {
        let rank = idx + 1;
        let entry = map.entry(asset_id.clone()).or_insert_with(|| FusedHit {
            asset_id: asset_id.clone(),
            rrf_score: 0.0,
            lexical_rank: None,
            vector_rank: None,
        });
        if entry.vector_rank.is_none() {
            entry.vector_rank = Some(rank);
            entry.rrf_score += 1.0 / (k + rank as f64);
        }
    }

    let mut fused: Vec<FusedHit> = map.into_values().collect();
    fused.sort_by(|a, b| {
        b.rrf_score
            .total_cmp(&a.rrf_score)
            .then_with(|| a.asset_id.cmp(&b.asset_id))
    });
    fused.truncate(limit);
    fused
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_boosts_items_matching_both_lexical_and_vector() {
        let lex = vec!["a1".to_string(), "a2".to_string(), "a3".to_string()];
        let vec_hits = vec!["a2".to_string(), "a4".to_string(), "a1".to_string()];
        let fused = rrf_fuse(&lex, &vec_hits, 60.0, 10);

        assert_eq!(fused.len(), 4);
        // a2 (rank 2 + rank 1) should beat a1 (rank 1 + rank 3) and single-channel hits
        assert_eq!(fused[0].asset_id, "a2");
        assert_eq!(fused[1].asset_id, "a1");
        assert_eq!(fused[0].lexical_rank, Some(2));
        assert_eq!(fused[0].vector_rank, Some(1));
    }
}
