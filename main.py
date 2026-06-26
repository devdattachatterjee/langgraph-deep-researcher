#!/usr/bin/env python3
"""
main.py — CLI Entry Point (Section 7.3.1)

Autonomous Multi-Agent Research Workflow Engine
Capstone Project | Praxis Tech School, Kolkata

Run the full 6-agent LangGraph pipeline from the command line:

    python main.py "What is the competitive landscape for GLP-1 drugs?"

Options:
    --output FILE   Write the markdown report to a file (default: stdout)
    --trace         Also print the full agent reasoning trace
    --json          Dump the entire final state as JSON (for debugging)
    --domain DOMAIN Force a research domain (investment|legal|pharma|consulting|general)

Environment variables required:
    OPENAI_API_KEY   — backbone LLM
    TAVILY_API_KEY   — web search

Optional:
    S2_API_KEY       — higher Semantic Scholar rate limits
    LLM_MODEL        — override default model (default: gpt-4o)
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Autonomous Multi-Agent Research Workflow Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Research question to investigate",
    )
    parser.add_argument(
        "--output", "-o",
        metavar="FILE",
        default=None,
        help="Write the markdown report to FILE (default: stdout)",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print the full agent reasoning trace after the report",
    )
    parser.add_argument(
        "--json",
        dest="dump_json",
        action="store_true",
        help="Dump the entire final ResearchState as JSON",
    )
    parser.add_argument(
        "--domain",
        choices=["investment", "legal", "pharma", "consulting", "general"],
        default=None,
        help="Force a specific research domain (overrides automatic detection)",
    )
    args = parser.parse_args()

    # ── Interactive prompt if no query given ──────────────────────────
    query = args.query
    if not query:
        print("Autonomous Multi-Agent Research Workflow Engine")
        print("=" * 50)
        query = input("Enter your research question: ").strip()
        if not query:
            print("No query provided. Exiting.")
            sys.exit(1)

    # ── Environment checks ────────────────────────────────────────────
    missing_keys = []
    if not os.environ.get("OPENAI_API_KEY"):
        missing_keys.append("OPENAI_API_KEY")
    if not os.environ.get("TAVILY_API_KEY"):
        missing_keys.append("TAVILY_API_KEY")
    if missing_keys:
        print(f"\n⚠️  Warning: Missing environment variables: {', '.join(missing_keys)}")
        print("   The pipeline will run but API calls will fail without valid keys.\n")

    # ── Run pipeline ──────────────────────────────────────────────────
    print(f"\n🔍 Research query: {query}")
    print("   Starting pipeline...\n")

    t0 = time.time()

    try:
        from graph import run_pipeline
        state = run_pipeline(query)
    except Exception as e:
        print(f"\n❌ Pipeline error: {e}")
        sys.exit(1)

    elapsed = time.time() - t0
    report: str = state.get("report") or "No report generated."
    contradictions = state.get("contradictions", [])
    docs = state.get("documents", [])
    trace = state.get("trace", [])

    # ── Print / save report ───────────────────────────────────────────
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"✅ Report written to: {args.output}")
    else:
        print("\n" + "=" * 60)
        print(report)

    # ── Stats ─────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print(f"⏱  Elapsed:              {elapsed:.1f}s")
    print(f"📄 Sources retrieved:    {len(docs)}")
    print(f"⚠️  Contradictions found: {len(contradictions)}")
    print(f"🔎 Agent steps logged:   {len(trace)}")

    if contradictions:
        print("\n── Contradiction Summary ──")
        for c in contradictions:
            severity_bar = "█" * int(c.severity * 10)
            print(f"  [{c.sub_question_id}] {severity_bar} ({c.severity:.0%}): {c.description[:80]}")

    # ── Optional trace output ─────────────────────────────────────────
    if args.trace and trace:
        print("\n── Agent Reasoning Trace ──")
        for t in trace:
            print(f"\n[{t.agent} | step {t.step}]")
            print(f"  Thought:  {t.thought}")
            print(f"  Action:   {t.action}")
            print(f"  Observe:  {t.observation}")
            if t.reflect:
                print(f"  Reflect:  {t.reflect}")
            print(f"  Confidence: {t.confidence:.2f}")

    # ── Optional JSON dump ────────────────────────────────────────────
    if args.dump_json:
        # Serialise state (Pydantic objects need .model_dump())
        def _serialise(obj):
            if hasattr(obj, "model_dump"):
                return obj.model_dump()
            if hasattr(obj, "__dict__"):
                return obj.__dict__
            return str(obj)

        state_dict = {k: v for k, v in state.items()}
        print("\n── Full State JSON ──")
        print(json.dumps(state_dict, default=_serialise, indent=2))


if __name__ == "__main__":
    main()
