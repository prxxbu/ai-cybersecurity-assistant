"""Rank-based metrics for labeled information-retrieval evaluation."""


def summarize_rankings(rankings: list[tuple[str, list[str]]]) -> dict:
    """Measure hit@1, hit@3, reciprocal rank and abstention for expected IDs."""
    if not rankings:
        raise ValueError("At least one labeled query is required")
    ranks = [hits.index(target) + 1 if target in hits else 0 for target, hits in rankings]
    size = len(ranks)
    return {
        "queries": size,
        "top1_hits": sum(rank == 1 for rank in ranks),
        "top3_hits": sum(1 <= rank <= 3 for rank in ranks),
        "mean_reciprocal_rank": sum(1 / rank for rank in ranks if rank) / size,
        "abstentions": sum(not hits for _, hits in rankings),
    }
