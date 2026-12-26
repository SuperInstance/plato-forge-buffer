"""Tests for the PLATO forge buffer - prioritized replay buffer.

The buffer keeps the highest priority entries, applies an overflow policy when
it is full, and can drain by room.
"""
import importlib.util
import os
import sys
import time

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = os.path.join(REPO_ROOT, "src", "plato_forge_buffer")


def _load_package():
    """Load the package from src/ so the relative import inside it resolves."""
    spec = importlib.util.spec_from_file_location(
        "plato_forge_buffer",
        os.path.join(PKG_DIR, "__init__.py"),
        submodule_search_locations=[PKG_DIR],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["plato_forge_buffer"] = module
    spec.loader.exec_module(module)
    return module


pkg = _load_package()


@pytest.fixture
def buf():
    return pkg.ForgeBuffer(capacity=10)


class TestPublicApi:
    def test_package_exposes_the_buffer(self):
        assert hasattr(pkg, "ForgeBuffer")
        assert "ForgeBuffer" in pkg.__all__

    def test_package_exposes_the_entry_and_the_policies(self):
        assert hasattr(pkg, "BufferEntry")
        assert hasattr(pkg, "BufferOverflowPolicy")
        assert hasattr(pkg, "EntryPriority")
        assert set(pkg.__all__) == {
            "BufferEntry", "BufferOverflowPolicy", "EntryPriority", "ForgeBuffer",
        }


class TestOrdering:
    def test_higher_priority_is_popped_first(self, buf):
        buf.push("low", {}, priority=1)
        buf.push("high", {}, priority=3)
        buf.push("mid", {}, priority=2)
        assert buf.pop().id == "high"
        assert buf.pop().id == "mid"
        assert buf.pop().id == "low"

    def test_equal_priority_is_popped_oldest_first(self, buf):
        buf.push("first", {}, priority=1)
        time.sleep(0.005)
        buf.push("second", {}, priority=1)
        assert buf.pop().id == "first"

    def test_peek_does_not_remove(self, buf):
        buf.push("a", {}, priority=2)
        buf.push("b", {}, priority=1)
        assert buf.peek().id == "a"
        assert buf.size == 2

    def test_pop_on_an_empty_buffer_returns_none(self, buf):
        assert buf.pop() is None
        assert buf.peek() is None


class TestCapacity:
    def test_push_reports_success(self, buf):
        assert buf.push("a", {"v": 1}) is True
        assert buf.size == 1

    def test_total_size_tracks_the_declared_sizes(self, buf):
        buf.push("a", {}, size=5)
        buf.push("b", {}, size=3)
        assert buf.total_size == 8

    def test_pop_releases_the_size(self, buf):
        buf.push("a", {}, size=5)
        buf.pop()
        assert buf.total_size == 0

    def test_block_policy_rejects_the_entry(self):
        b = pkg.ForgeBuffer(capacity=2, overflow="block")
        b.push("a", {})
        b.push("b", {})
        assert b.push("c", {}) is False
        assert b.size == 2
        assert b.stats["dropped"] == 1

    def test_drop_oldest_policy_evicts_the_oldest_entry(self):
        b = pkg.ForgeBuffer(capacity=2, overflow="drop_oldest")
        b.push("old", {}, priority=1)
        time.sleep(0.005)
        b.push("new", {}, priority=1)
        b.push("third", {}, priority=1)
        assert b.get("old") is None
        assert b.get("new") is not None
        assert b.get("third") is not None

    def test_drop_lowest_policy_evicts_the_lowest_priority_entry(self):
        b = pkg.ForgeBuffer(capacity=2, overflow="drop_lowest_priority")
        b.push("high", {}, priority=3)
        b.push("low", {}, priority=1)
        b.push("third", {}, priority=2)
        assert b.get("low") is None
        assert b.get("high") is not None

    def test_expand_policy_grows_the_capacity(self):
        b = pkg.ForgeBuffer(capacity=4, overflow="expand")
        for i in range(5):
            assert b.push(f"e{i}", {}) is True
        assert b.capacity == 6
        assert b.size == 5

    def test_peak_usage_is_recorded(self, buf):
        buf.push("a", {})
        buf.push("b", {})
        assert buf.stats["peak_usage"] == 2


class TestDraining:
    def test_drain_returns_everything_by_default(self, buf):
        buf.push("a", {})
        buf.push("b", {})
        drained = buf.drain()
        assert [e.id for e in drained] == ["a", "b"]
        assert buf.size == 0

    def test_drain_respects_a_limit(self, buf):
        buf.push("a", {})
        buf.push("b", {})
        buf.push("c", {})
        assert len(buf.drain(2)) == 2
        assert buf.size == 1

    def test_drain_by_room_keeps_the_other_rooms(self, buf):
        buf.push("a", {"v": 1}, room="x")
        buf.push("b", {"v": 2}, room="y")
        buf.push("c", {"v": 3}, room="x")
        drained = buf.drain_by_room("x")
        assert sorted(e.id for e in drained) == ["a", "c"]
        assert buf.size == 1
        assert buf.get("b") is not None

    def test_drained_count_is_tracked(self, buf):
        buf.push("a", {})
        buf.drain()
        assert buf.stats["drained"] == 1


class TestLookup:
    def test_get_returns_the_entry(self, buf):
        buf.push("a", {"v": 7})
        assert buf.get("a").data["v"] == 7

    def test_get_of_an_unknown_id_is_none(self, buf):
        assert buf.get("nope") is None

    def test_remove_takes_the_entry_out(self, buf):
        buf.push("a", {})
        buf.push("b", {})
        assert buf.remove("a") is True
        assert buf.size == 1
        assert buf.get("a") is None

    def test_remove_of_an_unknown_id_is_false(self, buf):
        assert buf.remove("nope") is False


class TestReporting:
    def test_by_room_counts_entries(self, buf):
        buf.push("a", {}, room="x")
        buf.push("b", {}, room="x")
        buf.push("c", {}, room="y")
        assert buf.by_room() == {"x": 2, "y": 1}

    def test_by_priority_counts_entries(self, buf):
        buf.push("a", {}, priority=1)
        buf.push("b", {}, priority=3)
        assert buf.by_priority() == {3: 1, 1: 1}

    def test_utilization_is_the_fill_ratio(self):
        b = pkg.ForgeBuffer(capacity=10)
        b.push("a", {})
        assert b.utilization == pytest.approx(0.1)

    def test_backpressure_is_reported_at_the_threshold(self):
        b = pkg.ForgeBuffer(capacity=10, backpressure_threshold=0.2)
        assert b.is_under_pressure is False
        b.push("a", {})
        b.push("b", {})
        assert b.is_under_pressure is True

    def test_stats_reports_the_whole_ledger(self, buf):
        buf.push("a", {}, room="x", size=2)
        stats = buf.stats
        assert stats["capacity"] == 10
        assert stats["size"] == 1
        assert stats["total_size_units"] == 2
        assert stats["overflow_policy"] == "drop_oldest"
        assert stats["by_room"] == {"x": 1}


class TestBatch:
    def test_push_batch_reports_how_many_were_stored(self, buf):
        pushed = buf.push_batch([
            {"id": "a", "data": {}},
            {"id": "b", "data": {}, "priority": 3},
        ])
        assert pushed == 2
        assert buf.size == 2

    def test_push_batch_skips_entries_the_buffer_refuses(self):
        b = pkg.ForgeBuffer(capacity=1, overflow="block")
        pushed = b.push_batch([
            {"id": "a", "data": {}},
            {"id": "b", "data": {}},
        ])
        assert pushed == 1
        assert b.size == 1


class TestEntry:
    def test_entry_defaults(self):
        entry = pkg.BufferEntry(id="a", data={})
        assert entry.priority == 1
        assert entry.size == 1
        assert entry.source == ""
        assert entry.room == ""

    def test_priority_enum_is_ordered(self):
        assert pkg.EntryPriority.LOW.value < pkg.EntryPriority.NORMAL.value
        assert pkg.EntryPriority.NORMAL.value < pkg.EntryPriority.HIGH.value
        assert pkg.EntryPriority.HIGH.value < pkg.EntryPriority.CRITICAL.value
