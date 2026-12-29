"""BM25-Wins-at-Scale 的切块：1,200 个 o200k_base token 一块，相邻重叠 100 token。

与 enterprise_paper_bm25.chunk_body 的切点逐 token 相同（同一个窗口算法），
所以同一份文本切出的块数必须等于论文 reference_checks.json 里的 reference_N_chunks。

对外接口与 chunking.chunk_document 相同，返回 [{heading, spans, content}]：
spans 是 Python 字符下标，content == source[start:end]，满足文件入库模式
「content 必须等于 source_content(source, spans)」的要求。

与 chunk_body 唯一可能的差别：窗口边界落在一个多字节字符的中间时，chunk_body 的
enc.decode 会在块首/块尾留下 U+FFFD；这里的块把那个字符整个包含进来。企业语料
几乎全是 ASCII，这类边界极少；test_chunking_wang.py 会逐块比对并统计差异个数。
"""

import threading

CHUNK_POLICY = "wang-o200k-1200-100"
CHUNK_TOKENS = 1200
OVERLAP_TOKENS = 100

_local = threading.local()


def encoder():
    """每个线程一份 tiktoken 编码器；词表缓存目录用 TIKTOKEN_CACHE_DIR 指定（服务器连不上外网）。"""
    if not hasattr(_local, "enc"):
        import tiktoken

        _local.enc = tiktoken.get_encoding("o200k_base")
    return _local.enc


def token_windows(count):
    """与 chunk_body 一致的窗口起止 (i, j)；count <= CHUNK_TOKENS 时只有一个窗口。"""
    if count <= CHUNK_TOKENS:
        return [(0, count)]
    windows, i = [], 0
    while i < count:
        windows.append((i, min(i + CHUNK_TOKENS, count)))
        if i + CHUNK_TOKENS >= count:
            break
        i += CHUNK_TOKENS - OVERLAP_TOKENS
    return windows


def chunk_document(source, target=CHUNK_TOKENS, path=None, **options):
    if target != CHUNK_TOKENS:
        raise ValueError(
            f"{CHUNK_POLICY} 的块长固定为 {CHUNK_TOKENS} token，--chunk-chars 必须是 {CHUNK_TOKENS}（收到 {target}）"
        )
    if options:
        raise ValueError(f"{CHUNK_POLICY} 不接受额外切块参数: {sorted(options)}")
    if not source.strip():
        return []
    enc = encoder()
    tokens = enc.encode(source, disallowed_special=())
    if len(tokens) <= CHUNK_TOKENS:
        return [{"heading": "", "spans": [(0, len(source))], "content": source}]
    text, offsets = enc.decode_with_offsets(tokens)
    if text != source:
        raise ValueError("o200k_base 解码结果与原文不一致，无法给出字符下标")
    chunks = []
    for i, j in token_windows(len(tokens)):
        start = offsets[i]
        end = offsets[j] if j < len(tokens) else len(source)
        chunks.append({"heading": "", "spans": [(start, end)], "content": source[start:end]})
    return chunks


def count_chunks(source):
    """只数块数（不算字符下标），与 chunk_body 同口径（空文本也算 1 块），给 reference_N_chunks 核对用。"""
    n =len(encoder().encode(source, disallowed_special=()))
    return len(token_windows(n))
