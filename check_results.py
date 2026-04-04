import json
import os
import argparse


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        content = f.read().strip()
    try:
        obj = json.loads(content)
        return obj if isinstance(obj, list) else [obj]
    except json.JSONDecodeError:
        return [json.loads(line) for line in content.splitlines() if line.strip()]


def check_model_results(model_name, categories, language="en"):
    base = f"data_all/data_{language}"
    result_base = f"result_all/result_{language}/{model_name}"

    all_ok = True

    for cat in categories:
        data_path = f"{base}/data_{cat}.json"
        result_path = f"{result_base}/data_{cat}_result.json"
        answer_path = f"{base}/possible_answer/data_{cat}.json"

        print(f"=== {cat} ===")

        # Check files exist
        for label, path in [("data", data_path), ("result", result_path), ("possible_answer", answer_path)]:
            if not os.path.exists(path):
                print(f"  [MISSING FILE] {label}: {path}")
                all_ok = False

        if not os.path.exists(result_path):
            print()
            continue

        data = load_jsonl(data_path)
        result = load_jsonl(result_path)
        possible = load_jsonl(answer_path)

        data_ids = {d["id"] for d in data}
        result_ids = {r["id"] for r in result}
        possible_ids = {p["id"] for p in possible}

        missing = data_ids - result_ids
        extra = result_ids - data_ids

        print(f"  Expected (data):    {len(data_ids)}")
        print(f"  Expected (answers): {len(possible_ids)}")
        print(f"  In results:         {len(result_ids)}")
        print(f"  Missing IDs:        {sorted(missing) if missing else 'None'}")
        print(f"  Extra IDs:          {sorted(extra) if extra else 'None'}")

        empty = [r["id"] for r in result if not r.get("result")]
        print(f"  Empty result field: {empty if empty else 'None'}")

        if missing or extra or empty:
            all_ok = False

        print()

    print("Overall:", "OK - all results complete" if all_ok else "INCOMPLETE - see issues above")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check completeness of model result files")
    parser.add_argument("--model", required=True, help="Model name (e.g. Qwen/Qwen3-8B)")
    parser.add_argument("--category", nargs="+", required=True, help="Categories to check")
    parser.add_argument("--language", default="en", choices=["en", "zh"])
    args = parser.parse_args()

    check_model_results(args.model, args.category, args.language)
