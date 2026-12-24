"""Run JavaScript from the demo and return what it prints as JSON."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")


def node(body, module="demo/forecast.js", **data):
    source = json.dumps((ROOT / module).as_uri())
    script = f"import * as demo from {source}; import {{ readFileSync }} from 'node:fs';"
    script += f"const input = JSON.parse(readFileSync(0)); {body}"
    command = ["node", "--input-type=module", "-e", script]
    result = subprocess.run(command, input=json.dumps(data).encode(), capture_output=True)
    assert result.returncode == 0, result.stderr.decode()
    return json.loads(result.stdout)
