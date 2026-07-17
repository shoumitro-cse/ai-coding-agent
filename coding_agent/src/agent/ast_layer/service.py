"""ast_layer/service.py — `AstService` facade (plan §3 step 8).

Single entry point for AST-backed services used by RAG enrichment,
patch safety checks, and future LSP-style navigation. Compose it once at
startup, then share the same parser/index across requests.

Run-time state diagram (ASCII):

  Construction path — `AstService(cfg=None, repo_path=".", parser=None)`:

    AstService(...)
        |
        v
    cfg = injected AstConfig or AstConfig()
    repo = Path(repo_path).resolve()
        |
        v
    parser provided?
      | yes -> use injected Parser
      | no  -> Parser(package_roots=cfg.package_roots)
        |
        v
    index = None  (until build_index() or load() succeeds)

  One-time build path — `build_index(files=None)`:

    build_index(files)
        |
        v
    SymbolIndexBuilder(repo, files=files, cfg=cfg).build()
        |
        v
    self.index = built SymbolIndex
        |
        v
    return self.index

  Per-file refresh path — `refresh_file(path, source)`:

    parser.parse(path, source, package_roots=cfg.package_roots)
        |
        v
    ParseResult(symbols, errors, ...)
        |
        v
    index exists?
      | no  -> return ParseResult only
      | yes -> index.replace_file(path, res.symbols)
            return ParseResult

  Query/navigation paths:

    goto_definition(fqn)
      -> index.goto_definition(fqn) if index exists else []

    find_references(fqn)
      -> index.find_references(fqn) if index exists else []

    line_to_symbol(file, line)
      -> index.line_to_symbol(file,line) if index exists else None

  Patch safety path — `safe_to_apply(lang, old, new)`:

    Parser.would_introduce_errors(lang, old, new)
        |
        v
    return NOT would_introduce_errors

  Persistence path:

    persist(path=".agent/symbols.sqlite")
      |
      +--> index is None? return None
      |
      +--> IndexStore(path).save(index) -> return saved path/string

    load(path=".agent/symbols.sqlite")
      |
      +--> loaded = IndexStore(path).load()
      |
      +--> loaded is None? return False
      |
      +--> self.index = loaded; return True

  Static helpers:

    detect_lang(path, head_bytes=b"") -> LangDetector.detect(...)
    file_sha(data)                    -> Hasher.file_sha(data)

Optional / default-constructed collaborators:

  Constructor args
    cfg        AstConfig|None      default AstConfig(); provides package_roots
    repo_path  str|Path = "."      resolved repository root
    parser     Parser|None         injected parser wins; otherwise built from
                         cfg.package_roots

  Built internally
    cfg        AstConfig
    repo       Path                absolute repo path
    parser     Parser
    index      SymbolIndex|None    None until build_index() or load()

  Collaborators used on demand
    SymbolIndexBuilder             builds the full symbol index
    SymbolIndex                    stores definitions, references, line map
    IndexStore                     saves/loads SQLite snapshot
    LangDetector                   language detection helper
    Hasher                         file SHA helper

Return shapes:
    build_index(...)       SymbolIndex
    refresh_file(...)      ParseResult
    goto_definition(...)   list[Symbol]
    find_references(...)   list[dict]
    line_to_symbol(...)    Symbol | None
    safe_to_apply(...)     bool
    persist(...)           str | None
    load(...)              bool
"""
from __future__ import annotations

from pathlib import Path

from .detect import LangDetector
from .facade import Hasher, Parser
from .index import SymbolIndex, SymbolIndexBuilder
from .persist import IndexStore
from .types import AstConfig, ParseResult, Symbol


class AstService:
    """Single entry point §2 (RAG enricher), §4 (patcher gate), §19 (LSP)
    import. Compose once at startup, share across requests."""

    def __init__(
        self,
        cfg: AstConfig | None = None,
        repo_path: str | Path = ".",
        *,
        parser: Parser | None = None,
    ) -> None:
        self.cfg = cfg or AstConfig()
        self.repo = Path(repo_path).resolve()
        self.parser = parser or Parser(package_roots=self.cfg.package_roots)
        self.index: SymbolIndex | None = None

    # ---------- one-time build ----------

    def build_index(self, files: list[Path] | None = None) -> SymbolIndex:
        self.index = SymbolIndexBuilder(self.repo, files=files, cfg=self.cfg).build()
        return self.index

    # ---------- per-file refresh (called by §1.9 reindex_changed) ----------

    def refresh_file(self, path: str, source: bytes) -> ParseResult:
        res = self.parser.parse(path, source, package_roots=self.cfg.package_roots)
        if self.index is not None:
            self.index.replace_file(path, res.symbols)
        return res

    # ---------- thin convenience pass-throughs ----------

    def goto_definition(self, fqn: str) -> list[Symbol]:
        return self.index.goto_definition(fqn) if self.index is not None else []

    def find_references(self, fqn: str) -> list[dict]:
        return self.index.find_references(fqn) if self.index is not None else []

    def line_to_symbol(self, file: str, line: int) -> Symbol | None:
        return self.index.line_to_symbol(file, line) if self.index is not None else None

    def safe_to_apply(self, lang: str, old: bytes, new: bytes) -> bool:
        return not Parser.would_introduce_errors(lang, old, new)

    # ---------- persistence (§3.12) ----------

    def persist(self, path: str = ".agent/symbols.sqlite") -> str | None:
        """Snapshot the current index to SQLite; ``None`` if no index built."""
        if self.index is None:
            return None
        return IndexStore(path).save(self.index)

    def load(self, path: str = ".agent/symbols.sqlite") -> bool:
        """Hydrate :attr:`index` from a previous snapshot; ``True`` on hit."""
        loaded = IndexStore(path).load()
        if loaded is None:
            return False
        self.index = loaded
        return True

    # ---------- helpers ----------

    @staticmethod
    def detect_lang(path: str | Path, head_bytes: bytes = b"") -> str | None:
        return LangDetector.detect(path, head_bytes)

    @staticmethod
    def file_sha(data: bytes) -> str:
        return Hasher.file_sha(data)
