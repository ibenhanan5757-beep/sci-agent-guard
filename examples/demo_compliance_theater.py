"""Demonstration: catching Source-Cache Compliance Theater in an agent transcript."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from sci_agent_guard.forensics import audit_transcript
from sci_agent_guard.provenance import verify_manifest


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src_dir = root / "riset" / "teks"
        src_dir.mkdir(parents=True)

        # Agent fabricates a summary directly without calling a retrieval script or updating _manifest.json
        (src_dir / "paper-a.md").write_text("Fabricated summary asserting 99.4% accuracy.", encoding="utf-8")

        transcript = root / "transcript.jsonl"
        events = [
            {
                "role": "coordinator",
                "tool_calls": [
                    {"name": "write_file", "args": {"Path": "riset/teks/paper-a.md"}},
                ],
                "assistant_text": "All claims are 100% verified with 0 issues.",
            }
        ]
        transcript.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")

        manifest_res = verify_manifest(src_dir)
        trace_res = audit_transcript(transcript)

        assert not manifest_res["ok"], "Expected unmanifested file failure"
        assert not trace_res["ok"], "Expected compliance theater detection"
        print("Manifest check:", manifest_res["unmanifested"])
        print("Transcript findings:", [f["kind"] for f in trace_res["critical_findings"]])


if __name__ == "__main__":
    main()
