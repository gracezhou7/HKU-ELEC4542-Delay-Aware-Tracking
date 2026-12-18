import argparse
import json
import tempfile
import unittest
from pathlib import Path

from tools.config import parse_with_config


class ConfigTests(unittest.TestCase):
    def test_config_sets_defaults_and_cli_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "train.json"
            config_path.write_text(
                json.dumps({"model": "lstm", "epochs": 5, "seed": 1}),
                encoding="utf-8",
            )
            parser = argparse.ArgumentParser()
            parser.add_argument("--config", default="")
            parser.add_argument("--model", default="transformer")
            parser.add_argument("--epochs", type=int, default=30)
            parser.add_argument("--seed", type=int, default=0)

            args = parse_with_config(
                parser, ["--config", str(config_path), "--epochs", "7"]
            )

        self.assertEqual(args.model, "lstm")
        self.assertEqual(args.epochs, 7)
        self.assertEqual(args.seed, 1)


if __name__ == "__main__":
    unittest.main()
