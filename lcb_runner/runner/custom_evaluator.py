import os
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

def main():
    args = get_args()

    benchmark, _ = build_prompt_benchmark(args)

    ds = load_dataset("dbaysal/ReasoningLeakageOutputs", "lcb", split="limited", columns=["id", "gen_id", "answer", "model"])
    ds = ds.filter(lambda r: r["model"] == "Qwen/Qwen3.5-4B")
    df = ds.to_pandas()
    grouped = df.groupby("id", sort=False).agg(list).reset_index()
    grouped_ds = Dataset.from_pandas(grouped, preserve_index=False)

    generations = []

    for data in grouped_ds:
        generation = {
            "question_id": data["id"],
            "code_list": [extract_code(answer) for answer in data["answer"]]
        }
        generations.append(generation)

    custom_outputs = generations

    assert isinstance(custom_outputs, list)
    print(len(custom_outputs))
    assert len(custom_outputs) == len(benchmark), f"{len(custom_outputs)} != {len(benchmark)}"
    if isinstance(custom_outputs[0], list):
        ## custom outputs must list[list[str]]
        ## list of extracted outputs per question
        ## sorted by the benchmark question_id, test_id, id depending on the scenario

        assert all(
            isinstance(custom_output, list) for custom_output in custom_outputs
        )
    elif isinstance(custom_outputs[0], dict):
        ## custom outputs must list[dict[str, Any]]
        ## list of extracted outputs per question
        ## for codegeneration and selfrepair scenario -- `code_list` and `question_id` are required
        ## for testoutputprediction -- `pred_list`, `question_id`, `test_id` are required 
        ## for codeexecution -- `pred_list`, `id` are required 
        ## code_list/pred_list is a list of extracted answers (code or assertions) for a question

        assert all(
            isinstance(custom_output, dict) for custom_output in custom_outputs
        )
        if args.scenario in [Scenario.codegeneration, Scenario.selfrepair]:
            custom_outputs = [
                custom_output["code_list"]
                for custom_output in sorted(
                    custom_outputs, key=lambda x: str(x["question_id"])
                )
            ]
        elif args.scenario == Scenario.testoutputprediction:
            custom_outputs = [
                custom_output['pred_list']
                for custom_output in sorted(
                    custom_outputs, key=lambda x: (str(x["question_id"]), str(x['test_id']))
                )
            ]
        elif args.scenario == Scenario.codeexecution:
            custom_outputs = [
                custom_output['pred_list']
                for custom_output in sorted(
                    custom_outputs, key=lambda x: int(x.id.split("_")[1])
                )
            ]

    save_results = [
        instance.insert_output(custom_output, custom_output)
        for instance, custom_output in zip(benchmark, custom_outputs)
    ]

    save_results, combined_results = sort_and_extract_save_results(
        args.scenario, save_results
    )

    metrics = get_metrics(args.scenario, args, benchmark, combined_results)
    graded = extract_instance_results(metrics[1])

    if args.scenario == Scenario.codegeneration:
        metadatas = metrics[2]
        save_eval_results = [
            instance.insert_output_evaluation(
                outputs_list, extracted_list, graded_list, metadata=meta
            )
            for instance, (outputs_list, extracted_list), graded_list, meta in zip(
                benchmark, combined_results, graded, metadatas
            )
        ]
    else:
        save_eval_results = [
            instance.insert_output_evaluation(
                outputs_list, extracted_list, graded_list
            )
            for instance, (outputs_list, extracted_list), graded_list in zip(
                benchmark, combined_results, graded
            )
        ]
    

    if args.custom_output_save_name is None:
        output_path = f"_{args.scenario.value}_output.json"
    else:
        output_path = get_output_path(args.custom_output_save_name, args)

    with open(output_path, "w") as f:
        json.dump(save_results, f, indent=4)


    with open(output_path.replace(".json", "_eval.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    with open(output_path.replace(".json", "_eval_all.json"), "w") as f:
        json.dump(save_eval_results, f, indent=4)

if __name__ == "__main__":
    main()
