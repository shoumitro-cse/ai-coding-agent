"""index/chunker.py — `AstChunker`.

Splits a source file into semantically coherent ``Chunk``s for indexing:

* For Python (``.py``) we use the stdlib ``ast`` module — one chunk per
    top-level class / function, plus one chunk for module-level statements
    ("preamble"). Nested defs that fit inside their parent are not re-split;
    oversized parents are window-split as a fallback.
* For Markdown (``.md`` / ``.mdx`` / ``.rst``) we split by ATX heading
    via :meth:`AstChunker.chunk_markdown`.
* For Jupyter (``.ipynb``) we extract one chunk per code cell via
    :meth:`AstChunker.chunk_notebook`.
* For every other language we fall back to a deterministic *line-window*
    splitter (``window_lines`` lines per chunk, ``overlap`` lines of
    overlap). This keeps the chunker dependency-free while still producing
    retrieval-friendly chunks.

Per the OOP rule (no free helpers in the public namespace), the markdown
/ notebook / per-file-cap / language-dispatch helpers that used to live
in ``chunker_extras.py`` are now methods on :class:`AstChunker` itself.

Run-time state diagram (ASCII):

    Construction path — `AstChunker(max_chars=4000, window_lines=80, overlap=10)`:

            AstChunker(...)
                        |
                        v
            validate window_lines > 0
            validate 0 <= overlap < window_lines
                        |
                        v
            store _max_chars, _win, _overlap

    Main language-aware path — `chunk(path, source, lang, max_chunks=MAX_CHUNKS_FILE)`:

            source.strip()?  no ──► return []
                        |
                     yes
                        |
                        v
            suffix = Path(path).suffix.lower()
                        |
            +-----+-----------------------------+
            | .ipynb?                           |
            +-----+-----------------------------+
                yes | no
                        v
            chunk_notebook()
                        |
                        | no
                        v
            markdown lang or .md/.mdx/.rst?
                        |
            +-----+-----------------------------+
            | yes                               | no
            v                                   v
            chunk_markdown()                    chunk_file()
                        |                              |
                        +--------------+---------------+
                                                     |
                                                     v
                            cap_chunks(chunks, max_chunks)
                                                     |
                                                     v
                                        return list[Chunk]

    Basic file path — `chunk_file(path, text)`:

            empty text? ──► return []
                        |
                        v
            path.endswith(".py")?
                | yes
                v
            _chunk_python(path, text)
                |
                +--> chunks found? return chunks
                |
                +--> parse failed / no chunks: fall through
                        |
                        v
            _chunk_lines(path, text)  (generic window fallback)

    Python AST path — `_chunk_python(path, text)`:

            ast.parse(text)
                |
                +--> SyntaxError: return [] so caller falls back to line windows
                |
                v
            tree.body empty? -> _chunk_lines(...)
                |
                v
            preamble = lines before first top-level class/function
                |
                +--> if non-empty: Chunk(kind="module")
                |
                v
            for each top-level class/function:
                start = node.lineno
                end = node.end_lineno or _guess_end(...)
                kind = "class" or "function"
                text_block length <= _max_chars?
                        | yes -> one Chunk(start,end,kind)
                        | no  -> _window_split(...) inside that def/class

    Markdown path — `chunk_markdown(path, source, max_lines=None)`:

            empty source? -> []
            find ATX heading lines (#, ##, ###, ...)
                |
                +--> no headings: AstChunker(window_lines=win)._chunk_lines(...)
                |
                +--> headings: each heading section becomes
                         Chunk(kind="heading:<heading text>")

    Notebook path — `chunk_notebook(path, source)`:

            json.loads(source)
                |
                +--> JSON error: return []
                |
                v
            for each nb.cells[i]:
                keep only cell_type == "code"
                source list -> join into string
                skip blank code cells
                emit Chunk(kind=f"cell[{i}]", span=(line,line+n-1))

    Window fallback / cap:

            _chunk_lines(path, text)
                    -> split text lines with `_window_split(kind="code")`

            _window_split(start,end,kind)
                    -> chunks of `_win` lines, advancing by `_win - _overlap`

            cap_chunks(chunks, max_chunks)
                    -> if already <= max_chunks: unchanged
                    -> else evenly downsample by step = len(chunks)//max_chunks

Optional / default-constructed collaborators:

    AstChunker constructor
        max_chars     int = 4000     max size for one Python def/class chunk
        window_lines  int = 80       generic/oversized chunk height
        overlap       int = 10       repeated lines between adjacent windows

    Built internally
        _max_chars    int
        _win          int
        _overlap      int

    External dependencies
        ast           stdlib parser for Python only
        json          stdlib parser for notebooks
        MAX_CHUNKS_FILE  default per-file cap from agent.index.types

Chunk shape:
        path   str
        span   tuple[int, int]  1-based inclusive (start_line, end_line)
        text   str              source text for this chunk
        kind   str              "module" | "class" | "function" |
                                                        "code" | "heading:<name>" | "cell[i]"
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

from agent.index.types import MAX_CHUNKS_FILE


@dataclass
class Chunk:
    path: str
    span: tuple[int, int]            # (start_line, end_line), 1-based inclusive
    text: str
    kind: str = "code"               # "module" | "class" | "function" | "code"


class AstChunker:
    def __init__(
        self,
        max_chars:    int = 4_000,
        window_lines: int = 80,
        overlap:      int = 10,
    ) -> None:
        if window_lines <= 0:
            raise ValueError("window_lines must be > 0")
        if overlap < 0 or overlap >= window_lines:
            raise ValueError("0 <= overlap < window_lines")
        self._max_chars = max_chars
        self._win = window_lines
        self._overlap = overlap

    # ---------- public API ----------

    def chunk_file(self, path: str, text: str) -> list[Chunk]:
        if not text.strip():
            return []
        if path.endswith(".py"):
            chunks = self._chunk_python(path, text)
            if chunks:
                return chunks
            # Fall through if AST parse failed.
        return self._chunk_lines(path, text)

    def chunk(self, path: str, source: str, lang: str,
              *, max_chunks: int = MAX_CHUNKS_FILE) -> list[Chunk]:
        """Single language-aware entry point used by :class:`CodeIndexer`.

        Picks the right strategy by extension / language, applies the
        per-file cap. Replaces the former ``chunker_extras.chunk_file``
        free function.
        """
        if not source.strip():
            return []
        suffix = Path(path).suffix.lower()
        if suffix == ".ipynb":
            chunks = self.chunk_notebook(path, source)
        elif lang == "markdown" or suffix in {".md", ".mdx", ".rst"}:
            chunks = self.chunk_markdown(path, source)
        else:
            chunks = self.chunk_file(path, source)
        return self.cap_chunks(chunks, max_chunks)

    # ---------- markdown ----------

    def chunk_markdown(self, path: str, source: str,
                       max_lines: int | None = None) -> list[Chunk]:
        """Split markdown by ATX headings (``#``, ``##``, ``###``)."""
        if not source.strip():
            return []
        win = max_lines or self._win
        lines = source.splitlines()
        breaks = [i for i, l in enumerate(lines) if l.lstrip().startswith("#")]
        if not breaks:
            return AstChunker(window_lines=win)._chunk_lines(path, source)
        breaks.append(len(lines))
        out: list[Chunk] = []
        for a, b in zip(breaks, breaks[1:]):
            body = "\n".join(lines[a:b])
            if not body.strip():
                continue
            heading = lines[a].lstrip("# ").strip() or "<section>"
            out.append(Chunk(path=path, span=(a + 1, b),
                              text=body, kind=f"heading:{heading[:60]}"))
        return out

    # ---------- jupyter notebook ----------

    @staticmethod
    def chunk_notebook(path: str, source: str) -> list[Chunk]:
        """Extract code cells from a ``.ipynb`` JSON; one chunk per cell."""
        try:
            nb = json.loads(source)
        except (json.JSONDecodeError, TypeError):
            return []
        out: list[Chunk] = []
        line = 1
        for i, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            body = cell.get("source", "")
            if isinstance(body, list):
                body = "".join(body)
            if not body.strip():
                continue
            n = body.count("\n") + 1
            out.append(Chunk(path=path, span=(line, line + n - 1),
                              text=body, kind=f"cell[{i}]"))
            line += n
        return out

    # ---------- per-file cap ----------

    @staticmethod
    def cap_chunks(chunks: list[Chunk],
                   max_chunks: int = MAX_CHUNKS_FILE) -> list[Chunk]:
        """Evenly downsample so a 50k-line minified bundle that slipped
        the binary check can't dominate the index."""
        if len(chunks) <= max_chunks:
            return chunks
        step = max(1, len(chunks) // max_chunks)
        return chunks[::step][:max_chunks]

    # ---------- python ----------

    def _chunk_python(self, path: str, text: str) -> list[Chunk]:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return []

        lines = text.splitlines()
        chunks: list[Chunk] = []
        body = list(tree.body)
        if not body:
            return self._chunk_lines(path, text)

        # 1) preamble: everything from line 1 up to the first top-level def/class.
        first_def_line = None
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                first_def_line = node.lineno
                break
        preamble_end = (first_def_line - 1) if first_def_line else len(lines)
        if preamble_end >= 1:
            preamble = "\n".join(lines[:preamble_end]).rstrip()
            if preamble.strip():
                chunks.append(Chunk(path=path, span=(1, preamble_end),
                                    text=preamble, kind="module"))

        # 2) one chunk per top-level def/class.
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            start = node.lineno
            end = getattr(node, "end_lineno", None) or self._guess_end(lines, start)
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            text_block = "\n".join(lines[start - 1:end])
            if len(text_block) <= self._max_chars:
                chunks.append(Chunk(path=path, span=(start, end), text=text_block, kind=kind))
            else:
                # Oversized → window-split inside the def.
                chunks.extend(self._window_split(path, lines, start, end, kind))

        return chunks

    @staticmethod
    def _guess_end(lines: list[str], start: int) -> int:
        # Used only if ast.end_lineno unavailable (very old Python). Walk
        # forward until a top-level (column 0, non-blank, non-decorator) line.
        i = start
        while i < len(lines):
            ln = lines[i]
            if ln and not ln[0].isspace() and not ln.startswith("@"):
                return i           # 1-based inclusive of previous line
            i += 1
        return len(lines)

    def _window_split(
        self, path: str, lines: list[str], start: int, end: int, kind: str,
    ) -> list[Chunk]:
        out: list[Chunk] = []
        i = start
        step = self._win - self._overlap
        while i <= end:
            j = min(i + self._win - 1, end)
            out.append(Chunk(
                path=path, span=(i, j),
                text="\n".join(lines[i - 1:j]),
                kind=kind,
            ))
            if j == end:
                break
            i += step
        return out

    # ---------- generic fallback ----------

    def _chunk_lines(self, path: str, text: str) -> list[Chunk]:
        lines = text.splitlines()
        if not lines:
            return []
        return self._window_split(path, lines, 1, len(lines), kind="code")
