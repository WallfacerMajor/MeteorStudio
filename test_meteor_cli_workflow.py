"""Static planning, safe references and real headless service composition."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import meteor_cli
from meteor_cli_color import COMMANDS as COLOR
from meteor_cli_workflow import COMMANDS as WORKFLOW


ARTIFACTS = Path(__file__).parent / "review-artifacts" / "rework-workflow-01"


class WorkflowTests(unittest.TestCase):
    def call(self, command, payload, extra=None):
        table = {**COLOR, **WORKFLOW, **(extra or {})}
        stream = io.StringIO()
        with patch.object(meteor_cli, "_commands", return_value=table), contextlib.redirect_stdout(stream):
            status = meteor_cli.main(["run", command, "--json", json.dumps(payload, ensure_ascii=False)])
        rows = stream.getvalue().splitlines()
        self.assertEqual(len(rows), 1)
        return status, json.loads(rows[0])

    def test_preflight_rejects_future_recursive_unknown_and_software_reference(self):
        base = {"steps": [{"id": "first", "command": "laboratory.metrics",
                           "input": {"source": "a.tif"}}]}
        status, response = self.call("workflow.validate", base)
        self.assertEqual(status, 0, response)
        self.assertEqual(response["result"]["step_count"], 1)
        bad = [
            {"steps": [{"id": "a", "command": "workflow.run", "input": {}}]},
            {"steps": [{"id": "a", "command": "laboratory.metrics", "input": {
                "source": {"$ref": {"step": "later", "path": ["result", "source"]}}}}]},
            {"steps": [{"id": "a", "command": "laboratory.metrics", "input": {
                "source": "a.tif", "unknown": 1}}]},
            {"steps": [base["steps"][0], {"id": "b", "command": "laboratory.metrics",
                "input": {"$ref": {"step": "first", "path": ["result"]}}}]},
            {"steps": [base["steps"][0], {"id": "b", "command": "laboratory.metrics",
                "input": {"source": {"$ref": {"step": ["first"], "path": ["result"]}}}}]},
        ]
        for payload in bad:
            status, response = self.call("workflow.validate", payload)
            self.assertEqual(status, 2, response)
        fake = {"run": lambda value: {}, "summary": "test", "schema": {
            "type": "object", "properties": {"siril": {"type": "string"}},
            "required": ["siril"], "additionalProperties": False}}
        payload = {"steps": [base["steps"][0], {"id": "unsafe", "command": "fake",
            "input": {"siril": {"$ref": {"step": "first", "path": ["result", "source"]}}}}]}
        status, response = self.call("workflow.validate", payload, {"fake": fake})
        self.assertEqual(status, 2, response)

    def test_real_balance_to_quality_and_failed_step_paths(self):
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory:
            root = Path(directory)
            source_dir = root / "原片 空格"
            source_dir.mkdir()
            source = source_dir / "夜空.tif"
            tifffile.imwrite(source, np.full((64, 96, 3), 23000, np.uint16), photometric="rgb")
            output = root / "结果 空格"
            plan = json.loads((Path(__file__).parent / "docs" / "workflows" /
                               "white_balance_quality.json").read_text(encoding="utf-8"))
            plan["steps"][0]["input"]["source"] = str(source)
            for step in plan["steps"]:
                step["input"]["output_dir"] = str(output)
            status, checked = self.call("workflow.validate", plan)
            self.assertEqual(status, 0, checked)
            status, response = self.call("workflow.run", plan)
            self.assertEqual(status, 0, response)
            self.assertEqual(response["result"]["status"], "complete")
            self.assertTrue(Path(response["result"]["last"]["result_path"]).is_file())
            failed = json.loads(json.dumps(plan))
            failed["steps"][1]["input"]["sources"][0]["$ref"]["path"].append("missing")
            status, response = self.call("workflow.run", failed)
            self.assertEqual(status, 3, response)
            self.assertEqual(response["error"]["failed_step"], "quality")
            self.assertEqual(response["error"]["completed"][0]["id"], "balance")
            self.assertTrue(Path(response["error"]["completed"][0]["result_path"]).is_file())

    def test_whole_response_reference_and_partial_batch_stop(self):
        echo = {"summary": "echo", "schema": {"type": "object", "properties": {
            "data": {"type": "object"}}, "required": ["data"], "additionalProperties": False},
            "run": lambda payload: {"copy": payload["data"]}}
        source = {"summary": "source", "schema": {"type": "object", "properties": {},
            "additionalProperties": False}, "run": lambda _: {"status": "complete", "value": 3}}
        plan = {"steps": [{"id": "a", "command": "source", "input": {}},
                          {"id": "b", "command": "echo", "input": {"data": {
                              "$ref": {"step": "a", "path": []}}}}]}
        status, response = self.call("workflow.run", plan, {"source": source, "echo": echo})
        self.assertEqual(status, 0, response)
        self.assertEqual(response["result"]["last"]["copy"]["result"]["value"], 3)
        source["run"] = lambda _: {"status": "complete_with_errors", "items": [
            {"status": "failed"}]}
        status, response = self.call("workflow.run", plan, {"source": source, "echo": echo})
        self.assertEqual(status, 3, response)
        self.assertEqual(response["error"]["failed_step"], "a")
        self.assertEqual(response["error"]["completed"], [])
        source["run"] = lambda _: {"status": "partial", "result_path": "partial.json"}
        status, response = self.call("workflow.run", plan, {"source": source, "echo": echo})
        self.assertEqual(status, 3, response)
        self.assertEqual(response["error"]["failed_step"], "a")
        self.assertEqual(response["error"]["failed_output"]["result_path"], "partial.json")


if __name__ == "__main__":
    unittest.main()
