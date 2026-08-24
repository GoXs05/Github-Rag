import argparse
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from app.ingest import scan_repo
from app.chunk import ChunkConfig, build_chunks_from_manifest, write_jsonl
from app.embed import EmbedConfig, embed_chunks_file
from app.index_faiss import FaissIndexConfig, build_faiss_index, save_faiss_index
from app.retrieve import RetrieveConfig, retrieve_top_k
from app.answer import AnswerConfig, answer_question, build_context_block


def main():
    parser = argparse.ArgumentParser(prog="rag_codebase", description="Codebase-Aware RAG CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ingest = sub.add_parser("ingest", help="Scan a local repo and list files to index")
    ingest.add_argument("--repo", required=True, help="Path to local GitHub repo")
    ingest.add_argument("--include-ext", nargs="*", default=None, help="Override allowed extensions (like .py .ts)")
    ingest.add_argument("--max-bytes", type=int, default=400_000, help="Skip files larger than this")
    ingest.add_argument("--print", action="store_true", help="Print selected files")
    ingest.add_argument("--out", default=None, help="Write JSONL manifest to this path")

    chunk = sub.add_parser("chunk", help="Chunk files from a manifest into line-ranged chunks")
    chunk.add_argument("--manifest", default="artifacts/manifest.jsonl", help="Path to manifest.jsonl")
    chunk.add_argument("--out", default="artifacts/chunks.jsonl", help="Write chunks JSONL here")
    chunk.add_argument("--max-lines", type=int, default=80)
    chunk.add_argument("--overlap", type=int, default=20)
    chunk.add_argument("--min-nonempty", type=int, default=5)
    chunk.add_argument("--py-only", action="store_true", help="Only chunk .py files")
    chunk.add_argument("--print", action="store_true", help="Print a preview of chunks")

    emb = sub.add_parser("embed", help="Embed chunks and write embeddings.npy & chunks_meta.jsonl")
    emb.add_argument("--chunks", default="artifacts/chunks.jsonl", help="Path to chunks.jsonl")
    emb.add_argument("--provider", choices=["st", "openai"], default="st")
    emb.add_argument("--st-model", default="sentence-transformers/all-MiniLM-L6-v2")
    emb.add_argument("--openai-model", default="text-embedding-3-small")
    emb.add_argument("--batch-size", type=int, default=64)
    emb.add_argument("--no-normalize", action="store_true", help="Disable L2 normalization")
    emb.add_argument("--out-emb", default="artifacts/embeddings.npy")
    emb.add_argument("--out-meta", default="artifacts/chunks_meta.jsonl")

    idx = sub.add_parser("index", help="Build and save a FAISS index from embeddings.npy")
    idx.add_argument("--emb", default="artifacts/embeddings.npy")
    idx.add_argument("--out", default="artifacts/index.faiss")
    idx.add_argument("--type", choices=["ip", "l2"], default="ip")

    sea = sub.add_parser("search", help="Semantic search over code chunks")
    sea.add_argument("--q", required=True, help="Question/query text")
    sea.add_argument("--index", default="artifacts/index.faiss")
    sea.add_argument("--meta", default="artifacts/chunks_meta.jsonl")
    sea.add_argument("--chunks", default="artifacts/chunks.jsonl")
    sea.add_argument("--top-k", type=int, default=5)
    sea.add_argument("--provider", choices=["st", "openai"], default="st")
    sea.add_argument("--st-model", default="sentence-transformers/all-MiniLM-L6-v2")
    sea.add_argument("--openai-model", default="text-embedding-3-small")

    ask = sub.add_parser("ask", help="Ask a question (vanilla or RAG)")
    ask.add_argument("--q", required=True, help="Question")
    ask.add_argument("--mode", choices=["vanilla", "rag"], default="rag")
    ask.add_argument("--model", default=None, help="OpenAI chat model (defaults to env OPENAI_MODEL or gpt-4o-mini)")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--provider", choices=["st", "openai"], default="st")
    ask.add_argument("--index", default="artifacts/index.faiss")
    ask.add_argument("--meta", default="artifacts/chunks_meta.jsonl")
    ask.add_argument("--chunks", default="artifacts/chunks.jsonl")
    ask.add_argument("--show-context", action="store_true", help="Print retrieved chunks")

    args = parser.parse_args()

    if args.cmd == "ingest":
        repo_path = Path(args.repo).resolve()
        files = scan_repo(
            repo_path=repo_path,
            include_ext=args.include_ext,
            max_bytes=args.max_bytes,
        )

        print(f"Repo: {repo_path}")
        print(f"Selected files: {len(files)}")

        if args.print:
            for f in files[:200]:
                print(f"- {f['rel_path']} ({f['bytes']} bytes)")
            if len(files) > 200:
                print(f"... and {len(files) - 200} more")

        if args.out:
            out_path = Path(args.out).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as w:
                for rec in files:
                    w.write(json.dumps(rec) + "\n")
            print(f"Wrote manifest: {out_path}")

    if args.cmd == "chunk":
        cfg = ChunkConfig(
            max_lines=args.max_lines,
            overlap=args.overlap,
            min_nonempty_lines=args.min_nonempty,
        )
        include_ext = {".py"} if args.py_only else None

        manifest_path = Path(args.manifest).resolve()
        chunks = build_chunks_from_manifest(manifest_path=manifest_path, cfg=cfg, include_ext=include_ext)

        out_path = Path(args.out).resolve()
        write_jsonl(chunks, out_path)

        print(f"Manifest: {manifest_path}")
        print(f"Chunks: {len(chunks)}")
        print(f"Wrote: {out_path}")

        if args.print:
            for c in chunks[:5]:
                print("----")
                print(c["chunk_id"])
                print(f"{c['rel_path']}:{c['start_line']}-{c['end_line']}")
                print(c["text"][:500])


    if args.cmd == "embed":
        cfg = EmbedConfig(
            provider=args.provider,
            st_model_name=args.st_model,
            openai_model=args.openai_model,
            batch_size=args.batch_size,
            normalize=not args.no_normalize,
        )

        chunks_path = Path(args.chunks).resolve()
        out_emb = Path(args.out_emb).resolve()
        out_meta = Path(args.out_meta).resolve()

        n, d = embed_chunks_file(
            chunks_path=chunks_path,
            out_embeddings_npy=out_emb,
            out_meta_jsonl=out_meta,
            cfg=cfg,
        )

        print(f"Chunks: {n}")
        print(f"Embedding dim: {d}")
        print(f"Wrote embeddings: {out_emb}")
        print(f"Wrote metadata: {out_meta}")


    if args.cmd == "index":
        emb_path = Path(args.emb).resolve()
        out_path = Path(args.out).resolve()

        emb = np.load(emb_path)
        cfg = FaissIndexConfig(index_type=args.type)
        index = build_faiss_index(emb, cfg)
        save_faiss_index(index, out_path)

        print(f"Loaded embeddings: {emb_path} {emb.shape} {emb.dtype}")
        print(f"Index type: {args.type}")
        print(f"Wrote FAISS index: {out_path}")


    if args.cmd == "search":
        cfg = RetrieveConfig(
            provider=args.provider,
            top_k=args.top_k,
            st_model_name=args.st_model,
            openai_model=args.openai_model,
            normalize=True,
        )
        results = retrieve_top_k(
            question=args.q,
            index_path=Path(args.index).resolve(),
            embeddings_meta_path=Path(args.meta).resolve(),
            chunks_path=Path(args.chunks).resolve(),
            cfg=cfg,
        )

        for r in results:
            print("----")
            print(f"#{r['rank']} score={r['score']:.4f}  {r['rel_path']}:{r['start_line']}-{r['end_line']}")
            print(r["chunk_id"])
            print(r["text"][:700])

    if args.cmd == "ask":
        load_dotenv()
        model = args.model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"

        cfg = AnswerConfig(
            mode=args.mode,
            model=model,
            temperature=0.0,
            top_k=args.top_k,
            provider=args.provider,
        )

        out = answer_question(
            question=args.q,
            cfg=cfg,
            index_path=str(Path(args.index).resolve()),
            meta_path=str(Path(args.meta).resolve()),
            chunks_path=str(Path(args.chunks).resolve()),
        )

        print(f"Mode: {out['mode']}")
        print("---- ANSWER ----")
        print(out["answer"])

        if args.mode == "rag":
            print("\n---- CITATIONS (retrieved) ----")
            for c in out["citations"]:
                print(c)

            if args.show_context:
                print("\n---- CONTEXT ----")
                print(build_context_block(out["retrieved"]))


if __name__ == "__main__":
    main()
