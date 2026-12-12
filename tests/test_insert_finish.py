"""CPU-only checks for the final Insert episode acknowledgement."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, call, sentinel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experience_classes import finish_insert_episode


class InsertFinishTest(unittest.TestCase):
    def setUp(self):
        self.trace = Mock()
        self.trace.manager.latest_step.return_value = 1501

    def finish(self, *, success=True, fault=False, updates=6, checkpoint=True):
        finish_insert_episode(
            sink=self.trace.sink, client=self.trace.client, manager=self.trace.manager,
            save_checkpoint=self.trace.save, agent=sentinel.agent, step=1501,
            success=success, device_fault=fault, updates_completed=updates,
            checkpoint_model=checkpoint,
        )

    def test_updated_episode_waits_for_exact_checkpoint_before_ack(self):
        self.finish()
        self.assertEqual(self.trace.mock_calls, [
            call.sink.flush_all(),
            call.save(self.trace.manager, sentinel.agent, 1501),
            call.manager.wait_until_finished(),
            call.manager.latest_step(),
            call.client._call_operation("finish_episode", {"success": True}),
        ])

    def test_labeled_failure_without_update_flushes_and_acknowledges(self):
        self.finish(success=False, updates=0)
        self.assertEqual(self.trace.mock_calls, [
            call.sink.flush_all(),
            call.client._call_operation("finish_episode", {"success": False}),
        ])

    def test_disabled_checkpoint_skips_model_write(self):
        self.finish(checkpoint=False)
        self.assertEqual(self.trace.mock_calls, [
            call.sink.flush_all(),
            call.client._call_operation("finish_episode", {"success": True}),
        ])

    def test_abort_never_acknowledges_or_saves_a_model(self):
        self.finish(fault=True, success=False)
        self.assertEqual(self.trace.mock_calls, [call.sink.flush_all()])

    def test_persistence_error_never_acknowledges(self):
        for stage in ("sink.flush_all", "save", "manager.wait_until_finished", "manager.latest_step"):
            with self.subTest(stage=stage):
                self.trace.reset_mock(side_effect=True)
                failing = self.trace
                for name in stage.split("."):
                    failing = getattr(failing, name)
                failing.side_effect = OSError("write failed")
                with self.assertRaises(OSError):
                    self.finish()
                self.trace.client._call_operation.assert_not_called()

    def test_missing_or_stale_checkpoint_never_acknowledges(self):
        for latest in (None, 1342):
            with self.subTest(latest=latest):
                self.trace.reset_mock()
                self.trace.manager.latest_step.return_value = latest
                with self.assertRaises(RuntimeError):
                    self.finish()
                self.trace.manager.wait_until_finished.assert_called_once_with()
                self.trace.client._call_operation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
