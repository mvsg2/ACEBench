"""
run_simulation.py — Benchmark runner using SimulationInference.

Runs ACEBench for qwen3-4b, qwen3-8b, qwen3-14b, and gemma-3-27b-it
using rule-based extraction (no external API required).

Usage:
    python run_simulation.py --category atom --language en
"""

import argparse
import json
import os
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from model_inference.simulation_inference import SimulationInference
from category import ACE_DATA_CATEGORY


SIMULATION_MODELS = ["qwen3-4b", "qwen3-8b", "qwen3-14b", "gemma-4-27b-it"]


def load_test_cases(base_path, filenames):
    cases = []
    for filename in filenames:
        file_path = os.path.join(base_path, filename)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                cases.extend(json.loads(line) for line in f)
        except FileNotFoundError:
            print(f"File not found: {file_path}")
        except json.JSONDecodeError:
            print(f"JSON parse error: {file_path}")
    return cases


def sort_json(file):
    if not os.path.exists(file):
        return
    data = []
    with open(file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    if not data:
        return
    try:
        if "multi_turn" in file and "agent" not in file:
            data = sorted(data, key=lambda x: tuple(map(int, x["id"].split("_")[-2:])))
        else:
            data = sorted(data, key=lambda x: int(x["id"].split("_")[-1]))
    except (ValueError, IndexError):
        pass
    with open(file, "w", encoding="utf-8") as f:
        for entry in data:
            json.dump(entry, f, ensure_ascii=False)
            f.write("\n")


def run_single(model_name, test_case, result_path, language):
    model = SimulationInference(
        model_name=model_name,
        language=language,
        max_dialog_turns=40,
    )

    test_id = test_case["id"]
    question = test_case["question"]
    functions = test_case["function"]
    time = test_case.get("time", "")
    profile = test_case.get("profile", "")

    if isinstance(functions, (dict, str)):
        functions = [functions]

    if "agent" in test_id:
        result, process_list = model.inference(question, functions, time, profile, test_case, test_id)
        entry = {"id": test_id, "result": result, "process": process_list}
    elif "preference" in test_id:
        result = model.inference(question, functions, time, profile, test_case, test_id)
        entry = {"id": test_id, "result": result}
    else:
        result = model.inference(question, functions, time, profile, test_case, test_id)
        entry = {"id": test_id, "result": result}

    model.write_result(entry, model_name, result_path)


def run_model(model_name, test_cases, result_path, language, num_threads=4):
    folder = os.path.join(result_path, model_name)
    os.makedirs(folder, exist_ok=True)

    # Collect already-completed IDs
    completed = set()
    for test_name in set(tc["id"].rsplit("_", 1)[0] for tc in test_cases):
        result_file = os.path.join(folder, f"data_{test_name}_result.json")
        if os.path.exists(result_file):
            with open(result_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        completed.add(json.loads(line)["id"])

    pending = [tc for tc in test_cases if tc["id"] not in completed]

    if not pending:
        print(f"  {model_name}: all {len(test_cases)} cases already complete, skipping.")
        return

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {
            executor.submit(run_single, model_name, tc, result_path, language): tc["id"]
            for tc in pending
        }
        with tqdm(total=len(futures), desc=f"  {model_name}", leave=True) as pbar:
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    print(f"\n  Error on {futures[future]}: {e}")
                pbar.update(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", nargs="+", default=["atom"],
                        help="Category to benchmark (e.g. atom, normal, test_all)")
    parser.add_argument("--language", type=str, default="en", choices=["en", "zh"])
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--models", nargs="+", default=SIMULATION_MODELS,
                        help="Models to simulate")
    args = parser.parse_args()

    paths = {
        "en": {"data": "./data_all/data_en/", "results": "./result_all/result_en/"},
        "zh": {"data": "./data_all/data_zh/", "results": "./result_all/result_zh/"},
    }
    data_path = paths[args.language]["data"]
    result_path = paths[args.language]["results"]

    test_names = list({
        name
        for cat in args.category
        for name in ACE_DATA_CATEGORY.get(cat, [cat])
    })
    # Exclude agent categories for simulation
    test_names = [n for n in test_names if "agent" not in n]
    test_files = [f"data_{n}.json" for n in test_names]

    test_cases = load_test_cases(data_path, test_files)
    print(f"Loaded {len(test_cases)} test cases across {len(test_names)} categories.")

    for model_name in args.models:
        print(f"\nRunning simulation for: {model_name}")
        run_model(model_name, test_cases, result_path, args.language, args.num_threads)

    # Sort result files
    for model_name in args.models:
        folder = os.path.join(result_path, model_name)
        for test_name in test_names:
            sort_json(os.path.join(folder, f"data_{test_name}_result.json"))

    print("\nSimulation complete. Run eval_main.py to compute scores.")


if __name__ == "__main__":
    main()
