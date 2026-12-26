import argparse
import json
from pathlib import Path


def extract_id(trace: dict) -> str:
    """Handle common trace ID keys (id, test_id, case_id)."""
    return str(trace.get("trace_id") or trace.get("id") or "UNKNOWN")


def extract_tool_calls(trace: dict) -> list:
    """Normalize tool calls to (name, args) tuples for clean comparison."""
    calls = trace.get("tool_calls") or trace.get("tools_called") or []
    normalized = []
    for c in calls:
        if isinstance(c, dict):
            name = c.get("name") or c.get("function", {}).get("name")
            args = c.get("arguments") or c.get("args") or c.get("function", {}).get("arguments")
            normalized.append((name, args))
        else:
            normalized.append(str(c))
    return normalized


def extract_policies(trace: dict) -> list:
    """Extract short headers or first lines of retrieved policy chunks."""
    docs = trace.get("retrieved_chunks") or []
    summaries = []
    for d in docs:
        if isinstance(d, dict):
            text = d.get("title") or d.get("id") or d.get("text") or d.get("content") or str(d)
        else:
            text = str(d)
        first_line = text.strip().splitlines()[0][:65]
        summaries.append(first_line)
    return summaries


def extract_answer(trace: dict) -> str:
    return (
        trace.get("final_answer")
        or trace.get("actual_output")
        or trace.get("answer")
        or trace.get("response")
        or ""
    ).strip()


def load_traces_by_id(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("traces", list(data.values()))
    return {extract_id(t): t for t in data}


def main():
    parser = argparse.ArgumentParser(description="Diff two RAG trace JSON files.")
    parser.add_argument("--base", default="data/raw_traces_day2.json")
    parser.add_argument("--new", default="data/raw_traces_day5.json")
    parser.add_argument("--show-answer", action="store_true", help="Also print answer text when it changed")
    args = parser.parse_args()

    base_map = load_traces_by_id(Path(args.base))
    new_map = load_traces_by_id(Path(args.new))
    all_ids = sorted(set(base_map) | set(new_map))

    changed_count = 0
    for tid in all_ids:
        b = base_map.get(tid, {})
        n = new_map.get(tid, {})

        b_tools, n_tools = extract_tool_calls(b), extract_tool_calls(n)
        b_pols, n_pols = extract_policies(b), extract_policies(n)
        b_ans, n_ans = extract_answer(b), extract_answer(n)

        tools_changed = b_tools != n_tools
        pols_changed = b_pols != n_pols
        ans_changed = b_ans != n_ans

        if not (tools_changed or pols_changed or ans_changed):
            continue

        changed_count += 1
        print("=" * 72)
        print(f"TRACE: {tid}")
        if tools_changed:
            print(f"  [TOOLS]    Day 2: {b_tools}")
            print(f"             Day 5: {n_tools}")
        if pols_changed:
            print(f"  [POLICIES] Day 2: {b_pols}")
            print(f"             Day 5: {n_pols}")
        if ans_changed and args.show_answer:
            print(f"  [ANSWER]   Day 2: {b_ans[:180].replace(chr(10), ' ')}")
            print(f"             Day 5: {n_ans[:180].replace(chr(10), ' ')}")
        elif ans_changed:
            print("  [ANSWER]   Changed (re-run with --show-answer to preview)")

    print("=" * 72)
    print(f"Summary: {changed_count}/{len(all_ids)} traces changed between {args.base} and {args.new}.")


if __name__ == "__main__":
    main()
