"""pytest plugin: cache the read-only Hub lookups that `kernels` repeats for every hub kernel load.

Each load asks the Hub for the publisher's trust status, the kernel repo's refs and its file tree.
A full transformers run makes tens of thousands of these calls and hits the Hub API rate limit
(429). Only `organization overview` and kernel-repo lookups are cached; failed calls are not.
Load it with PYTEST_PLUGINS=hub_api_cache so nested pytest runs pick it up too.
"""

import functools

try:
    from huggingface_hub import HfApi
except ImportError:
    HfApi = None


def _cache(name: str, applies=lambda kwargs: True, materialize: bool = False) -> None:
    original = getattr(HfApi, name, None)
    if original is None or getattr(original, "_ci_cached", False):
        return
    results: dict = {}

    @functools.wraps(original)
    def cached(self, *args, **kwargs):
        try:
            key = (getattr(self, "endpoint", None), getattr(self, "token", None),
                   args, tuple(sorted(kwargs.items())))
            hash(key)
        except TypeError:
            return original(self, *args, **kwargs)
        if not applies(kwargs):
            return original(self, *args, **kwargs)
        if key not in results:
            value = original(self, *args, **kwargs)
            results[key] = list(value) if materialize else value
        return iter(results[key]) if materialize else results[key]

    cached._ci_cached = True
    setattr(HfApi, name, cached)


def _is_kernel_repo(kwargs) -> bool:
    return kwargs.get("repo_type") == "kernel"


if HfApi is not None:
    _cache("get_organization_overview")
    _cache("list_repo_refs", applies=_is_kernel_repo)
    _cache("list_repo_tree", applies=_is_kernel_repo, materialize=True)
