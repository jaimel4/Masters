"""Tests for agents.tasks — task queue CRUD, dependencies, cycles, atomicity."""

from __future__ import annotations

import json
import threading

import pytest

from agents.tasks import Task, TaskQueue


@pytest.fixture
def tmp_queue(tmp_path):
    """Create a TaskQueue backed by a temporary file."""
    path = tmp_path / "test_queue.json"
    return TaskQueue(path=path)


# --- Basic CRUD ---


class TestTaskCreation:
    def test_create_task_defaults(self):
        t = Task()
        assert t.status == "pending"
        assert t.attempts == 0
        assert t.max_attempts == 3
        assert t.depends_on == []
        assert t.checkpoint_ids == []
        assert t.session_id is None

    def test_create_task_with_fields(self):
        t = Task(description="Test task", agent="planner", priority=5)
        assert t.description == "Test task"
        assert t.agent == "planner"
        assert t.priority == 5

    def test_to_dict_roundtrip(self):
        t = Task(description="Roundtrip", agent="writer", depends_on=["abc"])
        d = t.to_dict()
        t2 = Task.from_dict(d)
        assert t2.description == t.description
        assert t2.agent == t.agent
        assert t2.depends_on == t.depends_on

    def test_from_dict_ignores_unknown_fields(self):
        d = {"description": "Test", "unknown_field": "value"}
        t = Task.from_dict(d)
        assert t.description == "Test"


class TestQueueCRUD:
    def test_add_and_get(self, tmp_queue):
        t = Task(description="Add test", agent="planner")
        added = tmp_queue.add(t)
        assert added.id
        got = tmp_queue.get(added.id)
        assert got is not None
        assert got.description == "Add test"

    def test_get_nonexistent(self, tmp_queue):
        assert tmp_queue.get("nonexistent") is None

    def test_update(self, tmp_queue):
        t = tmp_queue.add(Task(description="Update me"))
        updated = tmp_queue.update(t.id, status="completed", result="Done")
        assert updated is not None
        assert updated.status == "completed"
        assert updated.result == "Done"
        assert updated.completed_at is not None

    def test_update_nonexistent(self, tmp_queue):
        assert tmp_queue.update("nonexistent", status="completed") is None

    def test_delete(self, tmp_queue):
        t = tmp_queue.add(Task(description="Delete me"))
        assert tmp_queue.delete(t.id) is True
        assert tmp_queue.get(t.id) is None

    def test_delete_nonexistent(self, tmp_queue):
        assert tmp_queue.delete("nonexistent") is False

    def test_list_all(self, tmp_queue):
        tmp_queue.add(Task(description="Task 1"))
        tmp_queue.add(Task(description="Task 2"))
        tasks = tmp_queue.list_all()
        assert len(tasks) == 2

    def test_list_by_status(self, tmp_queue):
        t1 = tmp_queue.add(Task(description="Pending", status="pending"))
        tmp_queue.add(Task(description="Done", status="completed"))
        pending = tmp_queue.list_by_status("pending")
        assert len(pending) == 1
        assert pending[0].id == t1.id

    def test_list_by_agent(self, tmp_queue):
        tmp_queue.add(Task(description="A", agent="planner"))
        tmp_queue.add(Task(description="B", agent="writer"))
        planner_tasks = tmp_queue.list_by_agent("planner")
        assert len(planner_tasks) == 1

    def test_unique_ids(self, tmp_queue):
        t1 = tmp_queue.add(Task())
        t2 = tmp_queue.add(Task())
        assert t1.id != t2.id


# --- Scheduling ---


class TestScheduling:
    def test_get_next_unblocked_empty(self, tmp_queue):
        assert tmp_queue.get_next_unblocked() is None

    def test_get_next_unblocked_simple(self, tmp_queue):
        tmp_queue.add(Task(description="Do it", agent="planner"))
        task = tmp_queue.get_next_unblocked()
        assert task is not None
        assert task.description == "Do it"

    def test_get_next_unblocked_respects_deps(self, tmp_queue):
        t1 = tmp_queue.add(Task(description="First", agent="planner"))
        tmp_queue.add(Task(description="Second", agent="planner", depends_on=[t1.id]))
        next_task = tmp_queue.get_next_unblocked()
        assert next_task.id == t1.id

    def test_get_next_unblocked_after_dep_complete(self, tmp_queue):
        t1 = tmp_queue.add(Task(description="First", agent="planner"))
        t2 = tmp_queue.add(Task(description="Second", agent="planner", depends_on=[t1.id]))
        tmp_queue.update(t1.id, status="completed")
        next_task = tmp_queue.get_next_unblocked()
        assert next_task.id == t2.id

    def test_get_next_unblocked_priority_order(self, tmp_queue):
        tmp_queue.add(Task(description="Low", agent="planner", priority=1))
        tmp_queue.add(Task(description="High", agent="planner", priority=10))
        next_task = tmp_queue.get_next_unblocked()
        assert next_task.description == "High"

    def test_get_next_unblocked_filters_by_agent(self, tmp_queue):
        tmp_queue.add(Task(description="Planner task", agent="planner"))
        tmp_queue.add(Task(description="Writer task", agent="writer"))
        task = tmp_queue.get_next_unblocked(agent="writer")
        assert task.agent == "writer"

    def test_get_next_unblocked_skips_max_attempts(self, tmp_queue):
        tmp_queue.add(Task(description="Retry", agent="planner", attempts=3, max_attempts=3))
        assert tmp_queue.get_next_unblocked() is None

    def test_requeue_interrupted(self, tmp_queue):
        t1 = tmp_queue.add(Task(description="Running", status="in_progress"))
        tmp_queue.add(Task(description="Pending", status="pending"))
        requeued = tmp_queue.requeue_interrupted()
        assert t1.id in requeued
        got = tmp_queue.get(t1.id)
        assert got.status == "pending"


# --- Cycle Detection ---


class TestCycleDetection:
    def test_no_cycle(self, tmp_queue):
        t1 = tmp_queue.add(Task(description="A"))
        t2 = tmp_queue.add(Task(description="B", depends_on=[t1.id]))
        assert not tmp_queue.has_cycle(t2.id, [t1.id])

    def test_direct_cycle(self, tmp_queue):
        t1 = tmp_queue.add(Task(description="A"))
        t2 = tmp_queue.add(Task(description="B", depends_on=[t1.id]))
        # Adding t1 -> t2 would create a cycle
        assert tmp_queue.has_cycle(t1.id, [t2.id])

    def test_indirect_cycle(self, tmp_queue):
        t1 = tmp_queue.add(Task(description="A"))
        t2 = tmp_queue.add(Task(description="B", depends_on=[t1.id]))
        t3 = tmp_queue.add(Task(description="C", depends_on=[t2.id]))
        # Adding t1 -> t3 would create a cycle: t1 -> t3 -> t2 -> t1
        assert tmp_queue.has_cycle(t1.id, [t3.id])

    def test_add_dependency_rejects_cycle(self, tmp_queue):
        t1 = tmp_queue.add(Task(description="A"))
        t2 = tmp_queue.add(Task(description="B", depends_on=[t1.id]))
        assert not tmp_queue.add_dependency(t1.id, t2.id)

    def test_add_dependency_accepts_valid(self, tmp_queue):
        t1 = tmp_queue.add(Task(description="A"))
        t2 = tmp_queue.add(Task(description="B"))
        assert tmp_queue.add_dependency(t2.id, t1.id)
        got = tmp_queue.get(t2.id)
        assert t1.id in got.depends_on


# --- Atomic Writes ---


class TestAtomicWrites:
    def test_file_persists_after_add(self, tmp_queue):
        tmp_queue.add(Task(description="Persist"))
        assert tmp_queue.path.exists()
        with open(tmp_queue.path) as f:
            data = json.load(f)
        assert len(data["tasks"]) == 1

    def test_empty_file_handled(self, tmp_queue):
        tmp_queue.path.write_text("")
        tasks = tmp_queue.list_all()
        assert tasks == []

    def test_corrupted_json_handled(self, tmp_queue):
        tmp_queue.path.write_text("{invalid json")
        tasks = tmp_queue.list_all()
        assert tasks == []


# --- Batch Operations ---


class TestBatchOps:
    def test_add_batch(self, tmp_queue):
        tasks = [Task(description=f"Task {i}", agent="planner") for i in range(5)]
        added = tmp_queue.add_batch(tasks)
        assert len(added) == 5
        all_tasks = tmp_queue.list_all()
        assert len(all_tasks) == 5

    def test_clear_completed(self, tmp_queue):
        tmp_queue.add(Task(description="Done", status="completed"))
        tmp_queue.add(Task(description="Pending", status="pending"))
        removed = tmp_queue.clear_completed()
        assert removed == 1
        assert len(tmp_queue.list_all()) == 1


# --- Concurrency ---


class TestConcurrency:
    def test_concurrent_adds(self, tmp_queue):
        """Multiple threads adding tasks should not corrupt the queue."""
        errors = []

        def add_task(i):
            try:
                tmp_queue.add(Task(description=f"Concurrent {i}", agent="planner"))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=add_task, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        tasks = tmp_queue.list_all()
        assert len(tasks) == 10
