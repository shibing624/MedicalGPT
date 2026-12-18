import json
import os
import tempfile
import unittest

from tools.validate_jsonl import validate_jsonl


class ValidateJsonlTest(unittest.TestCase):
    def _write_temp(self, lines):
        fd, path = tempfile.mkstemp(suffix=".jsonl")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        return path

    def test_valid_jsonl_with_blank_line(self):
        path = self._write_temp([
            json.dumps({"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]}),
            "",
        ])
        self.assertTrue(validate_jsonl(path))

    def test_non_dict_top_level_and_item_do_not_crash(self):
        path = self._write_temp([
            "123",
            json.dumps({"conversations": ["not_a_dict"]}),
        ])
        self.assertFalse(validate_jsonl(path))


if __name__ == "__main__":
    unittest.main()
