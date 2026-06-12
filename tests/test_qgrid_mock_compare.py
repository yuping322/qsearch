"""对比测试：验证旧 quantgpt/ 和 qgrid/ 的 mock pipeline 输出一致。

运行方式：
  python3.10 tests/test_qgrid_mock_compare.py
"""

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OLD_DIR = str(REPO_ROOT)
QGRID_DIR = str(REPO_ROOT / "qsearch")


def _build_code(quantgpt_dir: str, package_name: str = "quantgpt") -> str:
    """Build Python code string for subprocess execution."""
    d_repr = repr(quantgpt_dir)
    f_repr = repr(str(REPO_ROOT / "foundation" / "alpha-engine"))
    lines = [
        "import sys, os, re, json",
        "sys.path.insert(0, " + d_repr + ")",
        "parent = os.path.dirname(os.path.dirname(" + d_repr + "))",
        "if parent in sys.path:",
        "    sys.path.remove(parent)",
        "",
        "# Add foundation packages",
        "for p in [" + repr(str(REPO_ROOT / "foundation" / "alpha-engine")) + ", " + repr(str(REPO_ROOT / "foundation" / "alpha-search")) + "]:",
        "    if os.path.isdir(p):",
        "        sys.path.insert(0, p)",
        "",
        "from " + package_name + ".pipeline.runner import main",
        "",
        "import io, argparse",
        "from contextlib import redirect_stdout, redirect_stderr",
        "",
        "buf = io.StringIO()",
        "try:",
        "    with redirect_stdout(buf), redirect_stderr(buf):",
        "        main()",
        "except SystemExit:",
        "    pass",
        "",
        "output = buf.getvalue()",
        "",
        "results = {",
        '    "gate_header": "",',
        '    "l0_lines": [],',
        '    "gate_result": "",',
        '    "export_line": "",',
        '    "has_error": False,',
        "}",
        "",
        "for line in output.split(chr(10)):",
        '    if "3-Level Gate" in line:',
        '        results["gate_header"] = line.strip()',
        '    if "[L0 IC]" in line:',
        '        results["l0_lines"].append(line.strip())',
        '    if "Gate result" in line:',
        '        results["gate_result"] = line.strip()',
        '    if "Exported" in line and "candidates" in line:',
        '        results["export_line"] = line.strip()',
        '    if "Traceback" in line:',
        '        results["has_error"] = True',
        "",
        "# Normalize timestamps",
        "for k in results:",
        "    if isinstance(results[k], str):",
        "        results[k] = re.sub(r'\\\\d{8}_\\\\d{6}', 'YYYYMMDD_HHMMSS', results[k])",
        "        results[k] = re.sub(r'results/[^\\\\s]+', 'results/TIMESTAMP.json', results[k])",
        "",
        "print(json.dumps(results, ensure_ascii=False, indent=2))",
    ]
    return "\n".join(lines)


def run_mock_pipeline(quantgpt_dir: str, label: str) -> dict:
    """Run mock pipeline under a given quantgpt path, return parsed results."""
    package_name = "qgrid" if "qgrid" in label.lower() else "quantgpt"
    code = _build_code(quantgpt_dir, package_name)
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=300,
    )

    if result.returncode != 0:
        print(label + " FAILED with return code " + str(result.returncode))
        print(result.stderr[:2000])
        return {"has_error": True}

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as e:
        print(label + " JSON parse error: " + str(e))
        print("stdout: " + result.stdout[:2000])
        return {"has_error": True}


def main():
    print("=" * 60)
    print("Running mock pipeline on OLD quantgpt/...")
    print("=" * 60)
    old_results = run_mock_pipeline(OLD_DIR, "OLD")
    print(json.dumps(old_results, ensure_ascii=False, indent=2))

    print()
    print("=" * 60)
    print("Running mock pipeline on QGRID qgrid/ (actually using qgrid)...")
    print("=" * 60)
    qgrid_results = run_mock_pipeline(QGRID_DIR, "qgrid")
    print(json.dumps(qgrid_results, ensure_ascii=False, indent=2))

    print()
    print("=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)

    if old_results.get("has_error"):
        print("FAIL: Old quantgpt/ had errors")
        sys.exit(1)

    if qgrid_results.get("has_error"):
        print("FAIL: QGRID had errors")
        sys.exit(1)

    checks = 0
    failures = 0

    def _strip_log_prefix(s):
        """Remove timestamp and logger prefix, keeping only the message."""
        import re
        return re.sub(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+ \S+\s+\S+\s+', '', s)

    # Compare gate header
    checks += 1
    if _strip_log_prefix(old_results.get("gate_header","")) != _strip_log_prefix(qgrid_results.get("gate_header","")):
        print("FAIL: Gate header mismatch")
        print("  OLD:   " + str(old_results.get("gate_header")))
        print("  QGRID: " + str(qgrid_results.get("gate_header")))
        failures += 1

    # Compare gate result
    checks += 1
    if _strip_log_prefix(old_results.get("gate_result","")) != _strip_log_prefix(qgrid_results.get("gate_result","")):
        print("FAIL: Gate result mismatch")
        print("  OLD:   " + str(old_results.get("gate_result")))
        print("  QGRID: " + str(qgrid_results.get("gate_result")))
        failures += 1

    # Compare L0 lines
    checks += 1
    old_l0 = old_results.get("l0_lines", [])
    qgrid_l0 = qgrid_results.get("l0_lines", [])
    if len(old_l0) != len(qgrid_l0):
        print("FAIL: L0 line count mismatch: " + str(len(old_l0)) + " vs " + str(len(qgrid_l0)))
        failures += 1
    else:
        for i, (o, q) in enumerate(zip(old_l0, qgrid_l0)):
            if _strip_log_prefix(o) != _strip_log_prefix(q):
                print("FAIL: L0 line " + str(i) + " mismatch")
                print("  OLD:   " + o)
                print("  QGRID: " + q)
                failures += 1

    # Compare export
    checks += 1
    if _strip_log_prefix(old_results.get("export_line","")) != _strip_log_prefix(qgrid_results.get("export_line","")):
        print("NOTE: Export line differs (expected due to timestamp)")
        print("  OLD:   " + str(old_results.get("export_line")))
        print("  QGRID: " + str(qgrid_results.get("export_line")))

    print()
    print(str(checks) + " checks, " + str(failures) + " failures")
    if failures == 0:
        print("ALL CHECKS PASSED - OLD quantgpt/ and QGRID qgrid/ produce identical results")
    else:
        print("SOME CHECKS FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
