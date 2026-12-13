import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    IncLockRefResult,
    InitLoadBackParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.kv.plan import (
    TREE_TOKEN,
    TREE_WINDOW,
    TreeSlot,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import (
    ComponentType,
    tree_slot_ids,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci

# The window LMCache keeps (the tree's one window slot, as a one-window plan
# numbers it) and a further window, each by its sub-pool name and tree slot.
FIRST, SECOND = "window_4", "window_64"
SLOTS = (
    TreeSlot(component="FULL", family=TREE_TOKEN),
    TreeSlot(component="WINDOW_4", family=TREE_WINDOW, window=4),
)
FIRST_WINDOW = tree_slot_ids(SLOTS)["WINDOW_4"]
SECOND_WINDOW = ComponentType.of("WINDOW_64")

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture
def cache_class():
    # Exercise the real cache module without installing the optional MP service.
    metadata = ModuleType("lmcache.integration.sglang.lmcache_mp_metadata")
    metadata.LMCacheExternalFlow = mock.Mock()
    metadata.LMCachePendingStore = mock.Mock()
    connector = ModuleType("lmcache.integration.sglang.unified_lmcache_mp_connector")
    connector.UnifiedLMCacheMPConnector = mock.Mock()
    connector.pack_token_prefix = mock.Mock()
    with mock.patch.dict(
        sys.modules, {metadata.__name__: metadata, connector.__name__: connector}
    ):
        spec = importlib.util.find_spec(
            "sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.LMCacheUnifiedRadixCache


def _cache_and_request(cache_class, *, swa_enabled, swa_cursor=0):
    cache = cache_class.__new__(cache_class)
    cache.is_swa_enabled = swa_enabled
    cache._index_slots(SLOTS)
    cache.components = {FIRST_WINDOW: SimpleNamespace(window_sub_pool=FIRST)}
    cache.__dict__["_window_slot_sub_pools"] = {
        FIRST_WINDOW: FIRST,
        SECOND_WINDOW: SECOND,
    }
    cache.lmcache_connector = SimpleNamespace(aligned_swa_window_size=lambda: 4)
    flow = SimpleNamespace(
        load=SimpleNamespace(local_hit_tokens=2, device_indices=torch.arange(2, 8)),
        loaded_skip_tokens=0,
        total_hit=8,
        key=RadixKey(list(range(8))),
        prefix_published=False,
        mamba_value=None,
        free_mamba_after_load=False,
        request_mamba_value=None,
        allocated_request_mamba_for_load=False,
        load_req=None,
    )
    cache._external_flows = {"request": flow}
    req = SimpleNamespace(
        rid="request",
        kv=ReqKvInfo(
            req_pool_idx=0,
            kv_allocated_len=12,
            cache_protected_len=8,
            window_evicted_seqlens={SECOND: 6},
        ),
        priority=0,
        last_node=None,
        lock=None,
    )
    if swa_enabled:
        req.kv.set_evicted_seqlen(FIRST, swa_cursor)
    return cache, req, flow


@pytest.mark.parametrize("swa_cursor", [0, 6])
def test_external_swa_load_preserves_independent_cursors(cache_class, swa_cursor):
    cache, req, flow = _cache_and_request(
        cache_class, swa_enabled=True, swa_cursor=swa_cursor
    )

    cache._publish_external_loaded_prefix(req, token_ids_len=12)

    assert flow.prefix_published
    assert req.kv.cache_protected_len == 2
    assert req.kv.window_evicted_seqlens == {FIRST: max(swa_cursor, 4), SECOND: 6}


@pytest.mark.parametrize("swa_enabled", [False, True])
def test_mamba_publication_snapshots_component_cursors(cache_class, swa_enabled):
    cache, req, flow = _cache_and_request(cache_class, swa_enabled=swa_enabled)
    flow.mamba_value = torch.tensor([1], dtype=torch.int64)
    cache.req_to_token_pool = mock.Mock()
    cache.req_to_token_pool.req_to_token = torch.arange(12).reshape(1, 12)
    cache.insert = mock.Mock(return_value=InsertResult(prefix_len=8))
    cache.inc_lock_ref = mock.Mock(return_value=IncLockRefResult(node_id=42))
    matched = MatchResult(
        device_prefix_len=8,
        last_device_node=42,
        last_host_node=None,
        best_match_node=None,
    )

    with (
        mock.patch.object(UnifiedRadixCache, "match_prefix", return_value=matched),
        mock.patch.object(cache, "path_device_indices", return_value=torch.arange(8)),
    ):
        cache._publish_external_loaded_prefix(req, token_ids_len=12)

    insert_params = cache.insert.call_args.args[0]
    expected = {SECOND_WINDOW: 6}
    if swa_enabled:
        expected[FIRST_WINDOW] = 4
    assert insert_params.component_evicted_seqlens == expected
    req.kv.set_evicted_seqlen(SECOND, 99)
    assert insert_params.get_evicted_seqlen(SECOND_WINDOW) == 6
    assert req.kv.cache_protected_len == 8
    assert req.lock.receipt.node_id == 42
    assert flow.prefix_published
    assert flow.mamba_value is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_external_load_declines_when_rematch_loses_reserved_prefix(cache_class):
    cache = cache_class.__new__(cache_class)
    cache.window_sub_pools = mock.Mock(return_value=())
    cache.lmcache_connector = mock.Mock(chunk_size=256)
    cache._forward_stream = None
    cache._mamba_component = None
    cache.inc_lock_ref = mock.Mock()
    cache._allocate_external_slots = mock.Mock(return_value=torch.arange(3328))
    cache._retire_loaded_flow = mock.Mock()
    req = SimpleNamespace(
        rid="swa-rematch", prefix_len=3328, cache_request_handle="handle"
    )
    cache.prefetch_loaded_tokens_by_reqid = {"handle": 3328}
    cache.prefetch_loaded_storage_start_by_reqid = {"handle": 4096}
    cache._external_flows = {
        req.rid: SimpleNamespace(
            key=RadixKey(list(range(7424))),
            total_hit=7424,
            local_hit_tokens=4096,
            load=None,
            anchor_node=None,
            anchor_lock=None,
            lookup=SimpleNamespace(request_id=req.rid),
        )
    }
    # The Rust tree SWA gate can expose fewer L1 tokens when matching a
    # shortened key than when the lookup originally matched the full key.
    with mock.patch.object(
        UnifiedRadixCache,
        "match_prefix",
        return_value=SimpleNamespace(device_prefix_len=3328, last_device_node=1),
    ):
        params = InitLoadBackParams(best_match_node=1, host_hit_length=4096, req=req)
        assert cache.init_load_back(params) == (0, 1)

    cache.lmcache_connector.parallel_all_reduce.assert_called_once()
    cache._allocate_external_slots.assert_not_called()
    cache.lmcache_connector.submit_load.assert_not_called()
    cache._retire_loaded_flow.assert_called_once_with(req.rid)
    assert req.storage_hit_length == 0
    assert cache.prefetch_loaded_tokens_by_reqid == {}


@pytest.mark.parametrize(
    ("tracked", "protected", "finished", "submits_store"),
    [(None, 0, False, False), (256, 0, False, True),
     (None, 256, False, True), (None, 0, True, True)],
)
def test_extra_buffer_mamba_store_requires_a_checkpoint(
    cache_class, tracked, protected, finished, submits_store
):
    cache = cache_class.__new__(cache_class)
    cache._mamba_component = mock.Mock()
    cache.enable_mamba_extra_buffer = True
    cache._publish_external_loaded_prefix = mock.Mock()
    cache._retire_loaded_flow = mock.Mock()
    cache._submit_store = mock.Mock()
    cache._request_session_finish = mock.Mock()
    req = SimpleNamespace(
        rid="cold-chunk",
        bidir_prefix_len=-1,
        full_untruncated_fill_ids=list(range(512)),
        kv=SimpleNamespace(
            mamba_last_track_seqlen=tracked,
            cache_protected_len=protected,
        ),
        finished=lambda: finished,
    )

    def checkpoint(*args, **kwargs):
        req.kv.mamba_last_track_seqlen = None

    with mock.patch.object(UnifiedRadixCache, "checkpoint", side_effect=checkpoint):
        cache.checkpoint(req, up_to=512)

    assert cache._submit_store.called is submits_store
    cache._retire_loaded_flow.assert_called_once_with(req.rid)
    assert cache._request_session_finish.called is finished


@pytest.mark.parametrize("joint_hit", [0, 256])
def test_external_full_hint_only_extends_mamba_branch(cache_class, joint_hit):
    cache = cache_class.__new__(cache_class)
    cache.is_swa_enabled = False
    cache._mamba_component = SimpleNamespace(mamba_checkpoint_grid=256)
    cache._queued_lookups = {}
    cache.prefetch_loaded_tokens_by_reqid = {}
    cache.prefetch_loaded_storage_start_by_reqid = {}
    cache.window_sub_pools = mock.Mock(return_value=())
    cache.lmcache_connector = mock.Mock(chunk_size=256)
    cache.lmcache_connector.poll_lookup.return_value = joint_hit
    key = RadixKey(list(range(1024)))
    flow = SimpleNamespace(
        total_hit=None,
        local_hit_tokens=None,
        load=None,
        cancelled=False,
        lookup=SimpleNamespace(full_hit_tokens=768),
        key=key,
    )
    cache._external_flows = {"request": flow}
    handle = mock.Mock(spec=CacheRequestHandle, rid="request")
    req = SimpleNamespace(rid="request")
    root_match = MatchResult(0, None, None, None)

    with mock.patch.object(UnifiedRadixCache, "match_prefix", return_value=root_match):
        assert cache.check_prefetch_progress(handle)
        match = cache.match_prefix(MatchPrefixParams(key=key, req=req))

    assert match.device_prefix_len == 0
    assert match.host_hit_length == joint_hit
    assert match.full_kv_hit_length == 768
    assert match.mamba_branching_seqlen == 768
    assert cache.prefetch_loaded_tokens_by_reqid[handle] == joint_hit


def test_first_admission_submits_lookup_once(cache_class):
    cache = cache_class.__new__(cache_class)
    cache._queued_lookups = {"request": (RadixKey(list(range(256))), b"ids", 0, None)}
    cache._external_flows = {}
    cache._pending_stores = []
    cache.lmcache_connector = mock.Mock()
    cache.lmcache_connector.poll_lookup.return_value = None
    handle = mock.Mock(spec=CacheRequestHandle, rid="request")
    assert cache.has_pending_cache_operations()
    assert not cache.check_prefetch_progress(handle)
    assert not cache.check_prefetch_progress(handle)
    cache.lmcache_connector.submit_lookup.assert_called_once_with(
        "request", b"ids", local_hit_tokens=0, cache_salt=None
    )
