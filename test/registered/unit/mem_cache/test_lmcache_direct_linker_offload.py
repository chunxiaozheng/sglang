import importlib.util
import sys
from collections import deque
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _load_direct_linker():
    metadata = ModuleType("lmcache.integration.sglang.lmcache_mp_metadata")
    for name in (
        "LMCacheLinkerCollectedPrefix",
        "LMCacheLinkerPendingStore",
        "LMCacheLinkerQueuedLoad",
        "LMCacheLinkerStartedLoadBatch",
        "LMCacheLookupOperation",
    ):
        setattr(metadata, name, Mock())
    connector = ModuleType("lmcache.integration.sglang.unified_lmcache_mp_connector")
    connector.UnifiedLMCacheMPConnector = Mock()
    codec = ModuleType("lmcache.v1.common.token_codec")
    codec.num_packed_tokens = Mock()
    modules = {module.__name__: module for module in (metadata, connector, codec)}
    path = "sglang.srt.mem_cache.storage.lmcache.lmcache_direct_linker"
    with patch.dict(sys.modules, modules):
        spec = importlib.util.find_spec(path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.LMCacheDirectLinker


def test_tp_offload_finishes_only_after_the_wrappers_readiness_vote():
    linker_type = _load_direct_linker()
    linker = linker_type.__new__(linker_type)
    linker.connector = Mock(pp_size=1)
    linker.connector.ready_prefix_count.side_effect = AssertionError(
        "TP polling entered a nested collective"
    )
    linker.connector.complete_store.return_value = True
    ready = Mock()
    ready.query.return_value = True
    waiting = Mock()
    waiting.query.return_value = False
    linker._pending_stores = deque(
        (SimpleNamespace(operation=ready, request_id="ready"),
         SimpleNamespace(operation=waiting, request_id="waiting"))
    )
    linker._completed_stores = deque()

    assert linker.num_completed_offloads() == 1
    linker.connector.complete_store.assert_not_called()
    linker.connector.finish_request.assert_not_called()

    assert linker.pop_completed_offload()
    linker.connector.complete_store.assert_called_once_with(ready, synchronize=False)
    linker.connector.finish_request.assert_called_once_with("ready")
    assert linker.num_completed_offloads() == 0
