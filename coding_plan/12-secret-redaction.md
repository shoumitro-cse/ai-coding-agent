# 12. Secret redaction → don't leak credentials to the LLM

> **Class contract** (see [README → OOP requirements](README.md#oop-requirements))
>
> | File | Class | Notes |
> |---|---|---|
> | `llm/redact.py` | `Redactor` | regex/policy-based scrubber, `.scrub(payload)` |
> | `llm/redact.py` | `RedactingLLM(LLMClient)` | **decorator** wrapping any `LLMClient`; scrubs every outbound payload + log line |
>
> Composition (in `CLI.__init__`):
> `RedactingLLM(base_llm, Redactor())`.

[Section 1](01-code-indexing.md) happily indexes `.env`, `id_rsa`,
`config.yaml`, etc. and ships their contents to a third-party API. This
is the single most common breach pattern for coding agents. Block it at
three layers.

> Related: [1. Code indexing](01-code-indexing.md), [9. Tool / function calling](09-tool-calling.md)

## 12.1 Layer 1 — exclude obvious secret files

Add to `IGNORE_DIRS` / extend `should_index` in section 1.1:

```python
SECRET_FILE_NAMES = {
    ".env", ".env.local", ".env.production",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    ".npmrc", ".pypirc", ".netrc",
    "credentials", "credentials.json",
    "service-account.json",
}
SECRET_DIR_NAMES = {".aws", ".ssh", ".gnupg", ".kube", ".docker"}
SECRET_SUFFIXES  = {".pem", ".key", ".pfx", ".p12", ".keystore"}


class SecretPathPolicy:
    """Layer 1: refuse to even read these paths."""

    @classmethod
    def is_secret(cls, path: Path) -> bool:
        if path.name in SECRET_FILE_NAMES:
            return True
        if path.suffix in SECRET_SUFFIXES:
            return True
        return any(part in SECRET_DIR_NAMES for part in path.parts)
```

Wire it into the indexer:

```python
class IndexFilter:
    def should_index(self, path: Path) -> bool:
        if SecretPathPolicy.is_secret(path):
            return False
        # ... existing checks ...
        return True
```

## 12.2 Layer 2 — regex scan file contents

Even non-secret files leak keys (hardcoded tokens in config, comments,
test fixtures). Scan + redact before any LLM call.

```python
import re


class SecretRedactor:
    PATTERNS = [
        # provider-specific
        (re.compile(r"sk-[A-Za-z0-9]{32,}"),                "OPENAI_KEY"),
        (re.compile(r"sk-ant-[A-Za-z0-9_-]{32,}"),          "ANTHROPIC_KEY"),
        (re.compile(r"AKIA[0-9A-Z]{16}"),                   "AWS_ACCESS_KEY"),
        (re.compile(r"ghp_[A-Za-z0-9]{36}"),                "GITHUB_PAT"),
        (re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),       "SLACK_TOKEN"),
        # generic
        (re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]+?-----END[^-]+-----"), "PRIVATE_KEY"),
        (re.compile(r"(?i)(?:api[_-]?key|secret|token|password)\s*[:=]\s*['\"]([A-Za-z0-9_\-./+=]{16,})['\"]"), "GENERIC_SECRET"),
    ]

    def redact(self, text: str) -> tuple[str, list[str]]:
        found: list[str] = []
        for pat, label in self.PATTERNS:
            def _sub(m, label=label):
                found.append(label)
                return f"<REDACTED:{label}>"
            text = pat.sub(_sub, text)
        return text, found
```

## 12.3 Layer 3 — redact at the egress boundary

Even with the first two layers, defense-in-depth: run the redactor on
**every string** going out to the LLM API (system prompt, user
messages, tool results). One class, instantiated once at boot.

```python
class SafeLLMClient:
    def __init__(self, client, redactor: SecretRedactor):
        self._client, self._redactor = client, redactor

    def send(self, messages: list[dict], **kwargs):
        safe = []
        for m in messages:
            content = m["content"]
            if isinstance(content, str):
                content, hits = self._redactor.redact(content)
                if hits:
                    log.warning("redacted secrets in outbound message: %s", hits)
            safe.append({**m, "content": content})
        return self._client.messages.create(messages=safe, **kwargs)
```

All other code calls `SafeLLMClient.send(...)` — never the raw client.

## 12.4 Optional: use a real scanner

For higher recall, swap the regex list for `detect-secrets`,
`gitleaks`, or `trufflehog` — they ship hundreds of curated patterns
plus entropy heuristics. Run them at index time and refuse to embed
flagged chunks.

```bash
pip install detect-secrets
detect-secrets scan --all-files > .agent/secrets-baseline.json
```

## 12.5 Pitfalls

```text
- Allow-listing fixtures            → `EXAMPLE_KEY=sk-test...` test data
                                      will get redacted; tag with
                                      `# pragma: allowlist secret` and
                                      skip those lines
- Multi-line keys                   → use re.DOTALL or [\s\S] for PEM blocks
- Base64 / JWT entropy              → high false-positive rate; gate by length
- Tool RESULTS leak too             → redact apply_patch / read_file output,
                                      not just user messages
- Logs ship to a SaaS (Sentry, etc) → redact there as well, or you've just
                                      moved the leak
```

## Coding steps (class-based reference implementation)

**Default = free / offline:** local regex rule pack +
[`detect-secrets`](https://github.com/Yelp/detect-secrets) (Yelp, MIT)
+ `gitleaks` rule set converted to Python regexes — all open-source,
run in-process, no API key. Paid swap = Bearer / Nightfall managed
API behind the same `RedactorBackend` ABC.

Redaction is **four cooperating classes** behind a single
`RedactingLLM(inner_llm)` decorator. Sits in the standard LLM stack
(see [README §Final composition](README.md#final-composition-the-wiring))
so every outbound payload + log line is scrubbed.

### Step 0 — dataclasses

```python
@dataclass
class RedactConfig:
    enabled:        bool = True
    backends:       list[str] = field(default_factory=lambda: ["regex", "detect_secrets"])
    placeholder:    str  = "〈REDACTED:{kind}〉"
    sample_logging: bool = False     # never log raw matches

@dataclass
class RedactionHit:
    kind:   str          # "aws_access_key" | "github_pat" | "jwt" | ...
    span:   tuple[int, int]
    sample: str | None = None
```

### Step 1 — `RedactorBackend` ABC + concretes

```python
class RedactorBackend(ABC):
    @abstractmethod
    def scan(self, text: str) -> list[RedactionHit]: ...

class RegexRedactor(RedactorBackend):
    """Free / offline. Static rule pack: AWS, GCP, Azure, GitHub PATs,
    Slack/Stripe, JWTs, SSH private keys, generic high-entropy."""
    def __init__(self, rules: list[tuple[str, str]] | None = None): ...

class DetectSecretsRedactor(RedactorBackend):
    """Wrapper around Yelp detect-secrets (MIT, free)."""
    def scan(self, text: str) -> list[RedactionHit]: ...

class NightfallRedactor(RedactorBackend):
    """Opt-in paid backend behind [redact] backend = "nightfall"."""
```

### Step 2 — `Redactor`

```python
class Redactor:
    """Compose backends; replace each hit with a stable placeholder."""
    def __init__(self, cfg: RedactConfig, backends: list[RedactorBackend]):
        self.cfg, self.backends = cfg, backends
    def scrub(self, text: str) -> str: ...
    def scrub_messages(self, messages: list[dict]) -> list[dict]: ...
```

### Step 3 — `RedactingLLM(LLMClient)` (decorator)

```python
class RedactingLLM(LLMClient):
    """Wrap any LLMClient; scrubs every outbound payload + each log line."""
    def __init__(self, inner: LLMClient, redactor: Redactor):
        self._inner, self._red = inner, redactor
    def complete(self, messages, **kw):
        return self._inner.complete(self._red.scrub_messages(messages), **kw)
```

### Step 4 — wire it up

```python
# inside CLI.__init__  (per README §Final composition)
backends: list[RedactorBackend] = []
for name in self._cfg.redact.backends:
    if   name == "regex":          backends.append(RegexRedactor())
    elif name == "detect_secrets": backends.append(DetectSecretsRedactor())
    elif name == "nightfall":      backends.append(NightfallRedactor(...))
redactor = Redactor(self._cfg.redact, backends)
# Sits in the standard LLM decorator stack:
base_llm = self._build_llm()                          # default LocalLLMClient
llm = ResilientLLM(TracingLLM(RedactingLLM(           # ← here
          PromptCache(StreamingLLM(base_llm)), redactor)))
```

### Class-responsibility cheatsheet

| Class                  | Owns                                 | Swap when                       |
|------------------------|--------------------------------------|---------------------------------|
| `RedactorBackend`(ABC) | scan(text) → hits                    | Add a new detector              |
| `RegexRedactor`        | Free static rule pack                | — default                       |
| `DetectSecretsRedactor`| Yelp detect-secrets engine           | OSS upgrade                     |
| `NightfallRedactor`    | Managed cloud DLP                    | Compliance / classification     |
| `Redactor`             | Compose backends + placeholder swap  | Add per-tenant rule overlays    |
| `RedactingLLM`         | LLMClient decorator                  | Always-on (skip the decorator)  |

### Class diagram

```text
         ┌─────────────────┐
         │  RedactingLLM    │  ── decorator (LLMClient)
         └─┬──────┬───────┘
           │      │ wraps
           ▼      ▼
      ┌────────┐  inner LLMClient
      │ Redactor │
      └─┬──┬───┬─┘
        │  │   │
        ▼  ▼   ▼
   ┌──────┐ ┌───────────┐ ┌────────────┐
   │Regex │ │DetectSec  │ │ Nightfall  │
   │(free)│ │(Yelp, free)│ │ (paid)     │
   └──────┘ └───────────┘ └────────────┘

  Legend:  ◇── owns / composes
```

