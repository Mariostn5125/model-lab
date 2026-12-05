"""Discover public GGUF artifacts and engine releases without fetching weights."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
import re
from typing import BinaryIO, cast
from urllib.parse import quote, urlencode, urlsplit

from modellab.cache import MetadataCache, ScoutError, api_base, origin
from modellab.domain import HardwareProfile, Tensor, TensorStorage, ValidationError
from modellab.fit import MAX_BYTES, account_kv, account_weights
from modellab.metadata import normalize_gguf, read_gguf
from modellab.metadata.gguf import GGML_TYPES, GGUFError, GGUFLimits, GGUFMetadata

HF_BASE = "https://huggingface.co"
GITHUB_BASE = "https://api.github.com"
DEFAULT_ENGINE_REPOS = ("ggml-org/llama.cpp", "ikawrakow/ik_llama.cpp")
HEADER_BYTES = 2 * 1024**2
_MAX_FILES = 1000
_MAX_HEADER_FILES = 32
_REPO = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}")
_REVISION = re.compile(r"[a-fA-F0-9]{7,64}")
_QUANT = re.compile(r"(?<![A-Z0-9])(?:I?Q\d+(?:_[A-Z0-9]+){1,4}|BF16|F16|F32|FP16|FP32)(?![A-Z0-9])")
_SHARD = re.compile(r"(.*)-(\d{5})-of-(\d{5})\.gguf", re.IGNORECASE)


def _token_text(value: object, limit: int = 128) -> str | None:
    if isinstance(value, str) and 0 < len(value) <= limit and value.isprintable():
        return value
    return None


def _repo(value: object) -> str | None:
    return value if isinstance(value, str) and _REPO.fullmatch(value) else None


def _revision(value: object) -> str | None:
    return value.lower() if isinstance(value, str) and _REVISION.fullmatch(value) else None


def _size(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= MAX_BYTES else None


def _path(value: object) -> str | None:
    path = _token_text(value, 1024)
    if path and "\\" not in path and all(part not in ("", ".", "..") for part in path.split("/")):
        return path
    return None


def _rows(raw: object) -> list:
    if not isinstance(raw, list):
        raise ScoutError("invalid_metadata_response")
    return raw


def _models(raw: object) -> list[dict[str, object]]:
    models = []
    for row in _rows(raw):
        if isinstance(row, dict) and row.get("private") is not True:
            name = _repo(row.get("id")) or _repo(row.get("modelId"))
            if name:
                models.append({"name": name, "revision": _revision(row.get("sha"))})
    return models


def _files(raw: object) -> list[dict[str, object]]:
    files = []
    for row in _rows(raw):
        if not isinstance(row, dict) or row.get("type") != "file":
            continue
        path = _path(row.get("path"))
        if path is None or not path.lower().endswith(".gguf"):
            continue
        lfs = row.get("lfs")
        large_size = _size(lfs.get("size")) if isinstance(lfs, dict) else None
        files.append({"path": path, "size": large_size if large_size is not None else _size(row.get("size"))})
    return files


def _engine(raw: object) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise ScoutError("invalid_metadata_response")
    return {"default_branch": _token_text(raw.get("default_branch")), "stars": _size(raw.get("stargazers_count")),
            "archived": raw.get("archived") is True, "disabled": raw.get("disabled") is True,
            "pushed_at": _token_text(raw.get("pushed_at"), 32)}


def _releases(raw: object) -> list[dict[str, object]]:
    releases = []
    for row in _rows(raw):
        if isinstance(row, dict) and row.get("draft") is not True:
            tag = _token_text(row.get("tag_name"))
            if tag:
                releases.append({"tag": tag, "prerelease": row.get("prerelease") is True,
                                 "published_at": _token_text(row.get("published_at"), 32),
                                 "target": _token_text(row.get("target_commitish"))})
    return releases


@dataclass(frozen=True)
class Page:
    rows: list
    age_seconds: int
    stale: bool
    truncated: bool


def _pages(cache: MetadataCache, url: str, *, token: str, kind: str, project: Callable[[object], object],
           max_pages: int, limit: int) -> Page:
    seen: set[str] = set()
    rows: list = []
    age = 0
    stale = False
    for _ in range(max_pages):
        if url in seen:
            raise ScoutError("pagination_loop")
        seen.add(url)
        page = cache.json(url, token=token, kind=kind, project=project)
        batch = _rows(page.value)
        rows.extend(batch)
        age, stale = max(age, page.age_seconds), stale or page.stale
        if not page.next_page or len(rows) >= limit:
            return Page(rows[:limit], age, stale, len(rows) > limit or page.next_page is not None)
        url = page.next_page
    return Page(rows[:limit], age, stale, True)


class _HeaderStream:
    """Expose the reported file size while reading only bytes requested by the parser."""

    def __init__(self, read_bytes: Callable[[int], bytes], size: int, range_size: int) -> None:
        self.read_bytes, self.size, self.range_size = read_bytes, size, range_size
        self.position = 0

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if offset != 0 or whence not in (0, 2):
            raise GGUFError("unsupported GGUF stream seek")
        self.position = self.size if whence == 2 else 0
        return self.position

    def tell(self) -> int:
        return self.position

    def read(self, size: int) -> bytes:
        if size < 0 or self.position + size > self.range_size:
            raise GGUFError("GGUF header exceeds range budget")
        data = self.read_bytes(size)
        self.position += len(data)
        return data


def _header(cache: MetadataCache, url: str, *, hf_base: str, token: str, file_size: int | None) -> GGUFMetadata:
    def allow_redirect(target: str) -> bool:
        if origin(target) == origin(hf_base):
            return True
        parts = urlsplit(target)
        return (origin(hf_base) == origin(HF_BASE) and parts.scheme == "https"
                and parts.port in (None, 443) and parts.hostname.endswith((".hf.co", ".huggingface.co")))

    with cache.open(url, token=token, headers={"Range": f"bytes=0-{HEADER_BYTES - 1}"},
                    allow_redirect=allow_redirect) as reply:
        match = re.fullmatch(r"bytes 0-(\d{1,19})/(\d{1,19})", reply.headers.get("Content-Range", ""))
        if (reply.getcode() != 206 or not match
                or reply.headers.get("Content-Encoding", "identity").lower() != "identity"):
            raise ScoutError("invalid_gguf_range")
        end, size = map(int, match.groups())
        if not 0 <= end < min(size, HEADER_BYTES) or size > MAX_BYTES or (file_size is not None and size != file_size):
            raise ScoutError("invalid_gguf_range")
        return read_gguf(cast(BinaryIO, _HeaderStream(reply.read, size, end + 1)),
                         limits=GGUFLimits(metadata_bytes=HEADER_BYTES))


def _weight_summary(shards: list[GGUFMetadata], context: int) -> dict[str, object]:
    if not any(shard.tensors for shard in shards):
        raise ScoutError("missing_gguf_tensors")
    supported = {shard.values.get("general.architecture") for shard in shards
                 if isinstance(shard.values.get("general.architecture"), str)}
    family = next(iter(supported)) if len(supported) == 1 else None
    architecture = family if family in ("llama", "qwen2moe", "qwen3moe") else None
    try:
        model, quant = normalize_gguf(shards, model_id="scouted-model", revision="unknown",
                                      quantization_id="scouted-quantization", artifact_revision="unknown",
                                      artifact_digest="unverified-full-artifact")
    except ValidationError:
        # Even without a supported architecture, the parsed directory defines
        # exact storage for every tensor. Keep the KV and runtime assessment unknown.
        indices = [shard.values.get("split.no", 0) for shard in shards]
        if (any(type(index) is not int for index in indices)
                or set(indices) != set(range(len(shards)))
                or any(shard.values.get("split.count", 1) != len(shards) for shard in shards)):
            raise ScoutError("incomplete_gguf_shards") from None
        tensors, storage = [], []
        for index, shard in enumerate(shards):
            for entry in shard.tensors:
                name, block, payload, overhead, plain = GGML_TYPES[entry.ggml_type]
                tensors.append(Tensor(name=entry.name, shape=list(reversed(entry.shape)), role="unclassified", tied_to=None))
                storage.append(TensorStorage(tensor_name=entry.name, storage_type=name, block_elements=block,
                                             block_bytes=payload, overhead_bytes=overhead, alignment_bytes=shard.alignment,
                                             shard_id=f"shard-{index}", unquantized=plain))
        weights = account_weights(tensors, storage)
        return {"architecture": architecture, "weights_bytes": weights.total.allocated_bytes,
                "stored_weight_bytes": weights.total.stored_bytes, "kv_bytes": None}
    weights = account_weights(model.tensors, quant.tensors)
    kv_bytes = None
    if context <= model.context_limit_tokens:
        try:
            kv_bytes = account_kv(model.layers, requested_context_tokens=context, concurrency=1,
                                  key_cache_type="f16", value_cache_type="f16").total_bytes
        except ValidationError:
            pass
    return {"architecture": architecture, "weights_bytes": weights.total.allocated_bytes,
            "stored_weight_bytes": weights.total.stored_bytes, "kv_bytes": kv_bytes}


@dataclass(frozen=True)
class Candidate:
    model: str
    revision: str | None
    files: tuple[str, ...]
    file_sizes_bytes: tuple[int | None, ...]
    quantization: str | None
    file_size_lower_bound_bytes: int | None
    architecture: str | None
    weights_bytes: int | None
    kv_bytes: int | None
    fit: str
    assessment: str
    profile_screen: str
    cache_age_seconds: int
    stale: bool


@dataclass(frozen=True)
class EngineRepo:
    repository: str
    metadata: dict[str, object]
    releases: list[dict[str, object]]
    cache_age_seconds: int
    stale: bool


@dataclass(frozen=True)
class ScoutReport:
    profile_id: str
    placement_policy: str
    gpu_workload_budgets_bytes: tuple[int, ...]
    host_budget_bytes: int
    context_tokens: int
    candidates: list[Candidate]
    engines: list[EngineRepo]
    excluded_over_budget: int
    issues: list[dict[str, str]]
    truncated: bool

    def to_dict(self) -> dict[str, object]:
        return {"schema_version": 1, **asdict(self), "fit_settings": {
            "concurrency": 1, "cache_type": "f16", "weights_placement": "gpu_only", "runtime_overhead": "unknown",
        }}


def _artifacts(files: list) -> list[tuple[tuple[str, ...], tuple[int | None, ...], bool]]:
    groups: dict[str, dict[str, tuple[int | None, int, int]]] = {}
    for item in files:
        path = item["path"]
        split = _SHARD.fullmatch(path)
        key = split[1] + "-of-" + split[3] if split else path
        groups.setdefault(key, {}).setdefault(path, (_size(item["size"]), int(split[2]) if split else 1,
                                                       int(split[3]) if split else 1))
    artifacts = []
    for group in groups.values():
        members = sorted(group)
        sizes, numbers, counts = zip(*(group[file] for file in members))
        complete = set(counts) == {len(members)} and set(numbers) == set(range(1, len(members) + 1))
        artifacts.append((tuple(members), sizes, complete))
    return artifacts


def _discover_models(cache: MetadataCache, base: str, token: str, query: str, *,
                     max_pages: int, limit: int, read_headers: bool, context: int,
                     capacity: int, use_split: bool, issues: list[dict[str, str]]) -> tuple[list[Candidate], int, bool]:
    search_params = urlencode({"search": query, "filter": "gguf", "full": "true", "limit": min(limit, 100)})
    models = _pages(cache, base + "/api/models?" + search_params, token=token, kind="hf-models-v1",
                    project=_models, max_pages=max_pages, limit=limit)
    found: list[Candidate] = []
    excluded = header_requests = 0
    truncated = models.truncated
    seen: set[str] = set()
    for model in models.rows:
        name, revision = model["name"], model["revision"]
        if name in seen:
            continue
        seen.add(name)
        repo = quote(name, safe="/")
        ref = revision or "main"
        tree_url = f"{base}/api/models/{repo}/tree/{ref}?recursive=true"
        try:
            tree = _pages(cache, tree_url, token=token, kind="hf-files-v1", project=_files, max_pages=max_pages,
                          limit=_MAX_FILES)
        except ScoutError as error:
            issues.append({"source": "hugging_face_files", "code": str(error)})
            continue
        truncated = truncated or tree.truncated
        for files, sizes, complete in _artifacts(tree.rows):
            age, stale = max(models.age_seconds, tree.age_seconds), models.stale or tree.stale
            observed_size = sum(size for size in sizes if size is not None)
            file_size = observed_size if observed_size <= MAX_BYTES and any(size is not None for size in sizes) else None
            architecture = stored_weights = weights = kv = None
            assessment = "file_size_only" if file_size is not None else "size_unavailable"
            if not complete:
                assessment = "incomplete_shards"
            elif read_headers:
                urls = tuple(f"{base}/{repo}/resolve/{ref}/{quote(file, safe='/')}" for file in files)
                file_identity = sha256("\0".join(urls).encode("ascii")).hexdigest()

                def fetch() -> dict[str, object]:
                    nonlocal header_requests
                    if header_requests + len(urls) > _MAX_HEADER_FILES:
                        raise ScoutError("gguf_header_budget_exhausted")
                    header_requests += len(urls)
                    return _weight_summary([_header(cache, url, hf_base=base, token=token, file_size=size)
                                            for url, size in zip(urls, sizes, strict=True)], context)

                try:
                    metadata = cache.metadata(urls[0], kind=f"gguf-summary-v1-{context}-{file_identity}", fetch=fetch,
                                              source_revision=revision)
                    architecture = metadata.value["architecture"]
                    stored_weights = _size(metadata.value["stored_weight_bytes"])
                    weights, kv = _size(metadata.value["weights_bytes"]), _size(metadata.value["kv_bytes"])
                    age, stale = max(age, metadata.age_seconds), stale or metadata.stale
                    assessment = "weights_and_kv_accounted" if kv is not None else "weights_accounted"
                except ScoutError as error:
                    assessment = str(error)
                except ValidationError:
                    assessment = "gguf_metadata_unresolved"
            known = stored_weights + (kv or 0) if stored_weights is not None else None
            if known is not None and known > capacity:
                excluded += 1
                continue
            if weights is not None:
                screen = "within_combined_weight_budget" if use_split else "within_single_gpu_weight_budget"
            elif file_size is not None and file_size > capacity:
                screen = "file_size_above_gpu_budget"
            else:
                screen = "unverified"
            quant = _QUANT.search(files[0].rsplit("/", 1)[-1].upper())
            found.append(Candidate(name, revision, files, sizes, quant[0] if quant else None, file_size, architecture,
                                   weights, kv, "unknown", assessment, screen, age, stale))
    found.sort(key=lambda item: (item.profile_screen == "file_size_above_gpu_budget", item.weights_bytes is None,
                                 item.weights_bytes if item.weights_bytes is not None else
                                 item.file_size_lower_bound_bytes if item.file_size_lower_bound_bytes is not None else MAX_BYTES,
                                 item.model.casefold(), item.files))
    return found, excluded, truncated


def scout(cache: MetadataCache, profile: HardwareProfile, *, query: str = "", hf_base: str = HF_BASE,
          github_base: str = GITHUB_BASE, hf_token: str = "", github_token: str = "",
          engine_repos: tuple[str, ...] = DEFAULT_ENGINE_REPOS, max_pages: int = 3, limit: int = 20,
          context: int = 4096, read_headers: bool = False) -> ScoutReport:
    if (len(query) > 256 or (query and not query.isprintable()) or not 1 <= max_pages <= 20 or not 1 <= limit <= 100
            or not 1 <= context <= 2**31 - 1 or len(engine_repos) > 24 or any(_repo(repo) is None for repo in engine_repos)):
        raise ScoutError("invalid_scout_settings")
    hf_base, github_base = api_base(hf_base), api_base(github_base)
    budgets = tuple(gpu.workload_budget_bytes for gpu in profile.gpus)
    split = profile.placement_policy != "single_gpu"
    capacity = sum(budgets) if split else max(budgets)
    issues: list[dict[str, str]] = []
    candidates, excluded, truncated = _discover_models(cache, hf_base, hf_token, query, max_pages=max_pages,
                                                        limit=limit, read_headers=read_headers, context=context,
                                                        capacity=capacity, use_split=split, issues=issues)
    engines = []
    for repo in dict.fromkeys(engine_repos):
        path = github_base + "/repos/" + quote(repo, safe="/")
        try:
            item = cache.json(path, token=github_token, kind="github-repo-v1", project=_engine)
        except ScoutError as error:
            issues.append({"source": "github_repository", "code": str(error)})
            continue
        try:
            releases = _pages(cache, path + "/releases?per_page=20", token=github_token, kind="github-releases-v1",
                              project=_releases, max_pages=max_pages, limit=100)
        except ScoutError as error:
            issues.append({"source": "github_releases", "code": str(error)})
            releases = Page([], 0, False, False)
        truncated = truncated or releases.truncated
        engines.append(EngineRepo(repo, item.value, releases.rows, max(item.age_seconds, releases.age_seconds),
                                  item.stale or releases.stale))
    return ScoutReport(profile.id, profile.placement_policy, budgets, profile.host_ram_budget_bytes, context,
                       candidates, engines, excluded, issues, truncated)
