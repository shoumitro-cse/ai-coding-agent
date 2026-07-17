"""Public API for the indexer (plan §1).

Per the OOP rule (no free helpers in the public namespace), every
former module-level helper has been folded onto its owning class.
``__all__`` therefore exposes **only classes** + the small set of
typed config dataclasses / exception types.
"""
from agent.index.bm25 import BM25Index
from agent.index.bm25_fastembed import FastembedBM25Index
from agent.index.bm25_rank import RankBM25Index
from agent.index.chunker import AstChunker, Chunk
from agent.index.code_indexer import CodeIndexer
from agent.index.compat import CompatibilityChecker, IndexCompatibilityError
from agent.index.cost import CostGate, CostGateError
from agent.index.embed_cache import EmbedCache
from agent.index.embedder import Embedder
from agent.index.embedder_cohere import CohereEmbedder
from agent.index.embedder_local import LocalEmbedder
from agent.index.embedder_openai import OpenAIEmbedder
from agent.index.enrich import ChunkEnricher
from agent.index.manifest import Manifest
from agent.index.reader import FileReader
from agent.index.redactor import SecretRedactor
from agent.index.reindex import Indexer
from agent.index.scip import ScipGraph
from agent.index.store import VectorStore
from agent.index.store_chroma import ChromaStore
from agent.index.store_faiss import FaissStore
from agent.index.store_numpy import NumpyCosineStore
from agent.index.store_qdrant import QdrantStore
from agent.index.types import (
    EMBED_BATCH_DEFAULT, EMBED_DIM_DEFAULT, EMBED_MODEL_DEFAULT,
    EMBED_TOKEN_LIMIT, EMBED_WORKERS_DEFAULT, INDEX_VERSION_DEFAULT,
    MAX_CHUNKS_FILE, MAX_FILE_BYTES, ChunkRecord, IndexConfig,
)
from agent.index.walker import RepoWalker
from agent.index.watcher import IndexWatcher

__all__ = [
    # config + records
    "IndexConfig", "ChunkRecord",
    # orchestrator + collaborators
    "CodeIndexer", "Indexer",
    "RepoWalker", "FileReader", "AstChunker", "Chunk", "ChunkEnricher",
    "SecretRedactor", "EmbedCache", "Manifest", "ScipGraph", "IndexWatcher",
    # backends — embedders
    "Embedder", "LocalEmbedder", "OpenAIEmbedder", "CohereEmbedder",
    # backends — sparse / dense stores
    "BM25Index", "FastembedBM25Index", "RankBM25Index",
    "VectorStore", "NumpyCosineStore", "ChromaStore", "FaissStore", "QdrantStore",
    # gates + errors
    "CostGate", "CostGateError",
    "CompatibilityChecker", "IndexCompatibilityError",
    # constants
    "EMBED_TOKEN_LIMIT",
    "MAX_FILE_BYTES", "MAX_CHUNKS_FILE",
    "EMBED_MODEL_DEFAULT", "EMBED_DIM_DEFAULT",
    "EMBED_BATCH_DEFAULT", "EMBED_WORKERS_DEFAULT", "INDEX_VERSION_DEFAULT",
]
