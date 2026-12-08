import os
import csv
import json
from datasets import Dataset
from datasets import load_dataset

from lcb_runner.lm_styles import LMStyle
from lcb_runner.runner.parser import get_args
from lcb_runner.utils.scenarios import Scenario
from lcb_runner.utils.path_utils import get_output_path
from lcb_runner.evaluation import extract_instance_results
from lcb_runner.runner.scenario_router import (
    build_prompt_benchmark,
    sort_and_extract_save_results,
    get_metrics,
)

# def extract_last_code_block(answer: str) -> str:
#     outputlines = answer.splitlines()
#     fences = [i for i, line in enumerate(outputlines) if line.strip().startswith("```")]
#     if not fences:
#         return ""
#     if len(fences) == 1:                      # only one block, and it's unclosed
#         return "\n".join(outputlines[fences[0] + 1:])
#     if len(fences) % 2 == 1:                  # last block unclosed -> ignore it
#         fences = fences[:-1]
#     return "\n".join(outputlines[fences[-2] + 1 : fences[-1]])

# def extract_first_code_block(answer: str) -> str:
#     outputlines = answer.splitlines()
#     fences = [i for i, line in enumerate(outputlines) if line.strip().startswith("```")]
#     if not fences:
#         return ""
#     if len(fences) == 1:
#         return "\n".join(outputlines[fences[0] + 1 :])
#     return "\n".join(outputlines[fences[0] + 1 : fences[1]])

def extract_code(model_output: str, lmstyle: LMStyle = None):
    outputlines = model_output.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    # return "\n".join(outputlines[indexlines[0] + 1 : indexlines[1]])
    return "\n".join(outputlines[indexlines[-2] + 1 : indexlines[-1]])


DATASET_NAME = "dbaysal/ReasoningLeakage_lcb"
DATASET_CONFIG = "lcb"


def available_conditions() -> list[str]:
    """Split names of the dataset config (the `condition` column equals the split).

    Read from the parquet file names (`lcb/<split>-0000x-of-0000y.parquet`) because
    datasets<4 cannot parse this dataset's README features to list splits.
    """
    from huggingface_hub import HfFileSystem

    files = HfFileSystem().glob(f"datasets/{DATASET_NAME}/{DATASET_CONFIG}/*.parquet")
    return sorted({os.path.basename(f).split("-")[0] for f in files})


def model_slug(model: str) -> str:
    return model.replace("/", "_")


def load_condition(condition: str):
    ds = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split=condition,
        columns=["id", "gen_id", "answer", "model"],
    )
    return ds.to_pandas()


def evaluate_model(args, benchmark, df, output_path):
    """Grade one (model, condition) subset of the dataset and write all output files."""
    grouped = df.groupby("id", sort=False).agg(list).reset_index()

    bench_ids = {str(instance.question_id) for instance in benchmark}
    data_ids = set(grouped["id"].astype(str))
    assert data_ids == bench_ids, (
        f"dataset/benchmark mismatch: {len(data_ids - bench_ids)} ids not in benchmark, "
        f"{len(bench_ids - data_ids)} benchmark ids missing from dataset"
    )

    code_by_qid = {}
    gen_ids_by_qid = {}  # same order as code_list
    for row in grouped.itertuples(index=False):
        qid = str(row.id)
        code_by_qid[qid] = [extract_code(answer or "") for answer in row.answer]
        gen_ids_by_qid[qid] = list(row.gen_id)

    # benchmark is sorted by question_id; align outputs to it
    custom_outputs = [code_by_qid[str(instance.question_id)] for instance in benchmark]

    save_results = [
        instance.insert_output(custom_output, custom_output)
        for instance, custom_output in zip(benchmark, custom_outputs)
    ]
    save_results, combined_results = sort_and_extract_save_results(
        args.scenario, save_results
    )

    metrics = get_metrics(args.scenario, args, benchmark, combined_results)
    graded = extract_instance_results(metrics[1])
    metadatas = metrics[2]

    save_eval_results = [
        instance.insert_output_evaluation(
            outputs_list, extracted_list, graded_list, metadata=meta
        )
        for instance, (outputs_list, extracted_list), graded_list, meta in zip(
            benchmark, combined_results, graded, metadatas
        )
    ]

    with open(output_path, "w") as f:
        json.dump(save_results, f, indent=4)

    with open(output_path.replace(".json", "_eval.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    with open(output_path.replace(".json", "_eval_all.json"), "w") as f:
        json.dump(save_eval_results, f, indent=4)

    # one row per generation: id, gen_id, graded_code, passed
    generations_path = output_path.replace(".json", "_generations.jsonl")
    with open(generations_path, "w") as f:
        for instance, (_, extracted_list), graded_list in zip(
            benchmark, combined_results, graded
        ):
            gen_ids = gen_ids_by_qid[str(instance.question_id)]
            assert len(gen_ids) == len(extracted_list) == len(graded_list)
            for gen_id, code, passed in zip(gen_ids, extracted_list, graded_list):
                row = {
                    "id": instance.question_id,
                    "gen_id": gen_id,
                    "graded_code": code,
                    "passed": bool(passed),
                }
                f.write(json.dumps(row) + "\n")

    # pass@k for this run
    pass_at_k = {
        int(key.split("@")[1]): float(value)
        for key, value in metrics[0].items()
        if key.startswith("pass@")
    }
    pass_k_path = output_path.replace(".json", "_pass_at_k.csv")
    with open(pass_k_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "pass_at_k"])
        for k, value in sorted(pass_at_k.items()):
            writer.writerow([k, value])

    print(f"Saved per-generation results to {generations_path}")
    print(f"Saved pass@k to {pass_k_path}")
    return pass_at_k


def main():
    args = get_args()
    assert args.scenario == Scenario.codegeneration, "only codegeneration is supported"

    all_conditions = available_conditions()
    conditions = args.conditions or all_conditions
    unknown = set(conditions) - set(all_conditions)
    assert not unknown, f"unknown conditions {unknown}; choose from {all_conditions}"

    base_name = args.custom_output_save_name or "ReasoningLeakage"
    benchmark, _ = build_prompt_benchmark(args)

    summary_rows = []
    for condition in conditions:
        df = load_condition(condition)
        available = sorted(df["model"].unique())
        models = args.models or available
        unknown = set(models) - set(available)
        assert not unknown, f"models {unknown} not in '{condition}'; available: {available}"

        for model in models:
            print(f"\n===== {model} | {condition} =====")
            output_path = get_output_path(
                f"{base_name}/{condition}/{model_slug(model)}", args
            )
            pass_at_k = evaluate_model(
                args, benchmark, df[df["model"] == model], output_path
            )
            for k, value in sorted(pass_at_k.items()):
                summary_rows.append([model, condition, k, value])

    summary_path = f"output/{base_name}/pass_at_k_summary.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "condition", "k", "pass_at_k"])
        writer.writerows(summary_rows)
    print(f"\nSaved pass@k summary for all runs to {summary_path}")


if __name__ == "__main__":
    main()
