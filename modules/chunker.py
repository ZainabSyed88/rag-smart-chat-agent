from typing import List, Dict
 
def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    page_map: Dict[int, int] = None
) -> List[Dict]:
    """
    Character-based overlapping chunker.
    Returns a list of dicts: {chunk_id, content, page}
    'page' is estimated by finding the nearest starting page using page_map offsets.
    """
    chunks = []
    start = 0
    n = len(text)
 
    # Build sorted offsets from page_map for nearest page estimation
    offsets = sorted(page_map.keys()) if page_map else []
 
    def estimate_page(offset_start: int) -> int:
        if not offsets:
            return None
        # nearest offset not greater than offset_start
        nearest = 0
        for off in offsets:
            if off <= offset_start:
                nearest = off
            else:
                break
        return page_map.get(nearest, None)
 
    cid = 0
    while start < n:
        end = min(start + chunk_size, n)
        content = text[start:end].strip()
        page = estimate_page(start) if page_map else None
        if content:
            chunks.append({
                "chunk_id": cid,
                "content": content,
                "page": page,
            })
            cid += 1
        start = end - chunk_overlap  # overlap
        if start < 0:
            start = 0
        if start >= n:
            break
    return chunks