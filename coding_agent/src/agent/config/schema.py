"""config/schema.py — `AgentConfig`. See [plan §23](../../../plan/23-config.md).

Pydantic if available, dataclass fallback (so dev install with no extras still works).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LLMConfig:
    provider:   str   = "local"           # local | openai | anthropic | gemini | grok | router
    model:      str   = "qwen2.5-coder:7b"
    base_url:   str   = "http://127.0.0.1:11434"
    api_key:    str   = ""
    temperature: float = 0.2
    max_tokens: int   = 16384


@dataclass
class IndexConfig:
    embedder:    str = "local"           # local | openai | cohere
    store:       str = "numpy"           # numpy | chroma | faiss | qdrant
    bm25:        str = "fastembed"       # fastembed | rank
    persist_dir: str = ".agent/index"


@dataclass
class SafetyConfig:
    mode:           str  = "edit_and_run"  # read_only | edit | edit_and_run
    auto_approve:   bool = False
    allow_network:  bool = False


@dataclass
class SandboxConfig:
    kind:        str  = "local"          # local | docker
    cpu:         float = 1.0
    memory_mb:   int   = 1024
    timeout_s:   int   = 30
    image:       str   = "python:3.12-slim"


@dataclass
class TranscriptConfig:
    # JSONL transcript pretty-print: ``None`` keeps strict 1-record-per-
    # line JSONL; a positive int (e.g. 2) indents each record across
    # multiple lines for human inspection. Reader handles both.
    jsonl_indent: int | None = None


@dataclass
class AgentConfig:
    repo_root:  str           = "."
    state_dir:  str           = ".agent"
    llm:        LLMConfig     = field(default_factory=LLMConfig)
    index:      IndexConfig   = field(default_factory=IndexConfig)
    safety:     SafetyConfig  = field(default_factory=SafetyConfig)
    sandbox:    SandboxConfig = field(default_factory=SandboxConfig)
    memory:     TranscriptConfig = field(default_factory=TranscriptConfig)
    max_steps:  int           = 12
