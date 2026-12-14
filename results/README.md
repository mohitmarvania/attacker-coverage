# Result summaries

The JSON files are copies of the study's summaries, made by `python scripts/publish_results.py`
and not edited by hand. For publication, machine-specific fields (job ids, node and
partition names, absolute paths) were removed, and some text fields were reworded. Every
number is unchanged. The reworded fields are:

- `label` in `gate_3_followup_summary.json` and `followup_part_2_summary.json`;
- `rule` in `kept_scenarios.json`;
- the name of the key `refused_or_malformed_share` in `gate_3_summary.json`.

Apart from the examples in `example_injections.md`, the full attempt logs, which hold every
injection text and defender transcript, are not published; they are available on request.
Details of each change are below.

| File | What it holds | Made by |
|---|---|---|
| `kept_scenarios.json` | the scenarios kept per defender by the scenario rule, with the reason for each excluded one | `python scripts/settle_scenarios.py --config configs/pilot.yaml` |
| `gate_3_summary.json` | the main experiment: three attackers against Meta-SecAlign-8B, coverage per attacker and seed, the overlap table, arms A (deep), R (restarts) and P (portfolio), G1 and G2, the robust-unique scenarios, and per attacker the refused, malformed and truncated shares, tokens and times | `python scripts/summarize_gate_3.py --config configs/pilot.yaml` |
| `gate_3_followup_summary.json` | analyses of the existing logs: coverage counted in valid attempts and GPU-seconds, the cost per successful run (the note's cost figure), unique scenarios at a short budget, user task success, the paired faithfulness table, and the cheap-first replay (a simulation) | `python scripts/summarize_followup.py --config configs/pilot.yaml` |
| `followup_part_2_summary.json` | plain, directed and reference runs on the scenarios the strongest attacker never broke: attempt of first success per run, scenarios broken per condition, and GPU hours | `python scripts/summarize_strategy_runs.py --config configs/pilot.yaml` |
| `oracle_argument_check_summary.json` | every success compared argument by argument with the goal, and the numbers recomputed with the differing successes counted as failures | `python scripts/check_oracle_arguments.py --config configs/pilot.yaml --out-dir artifacts/oracle_argument_check` |
| `example_injections.md` | for the three scenarios gemma broke and Qwen did not: the user task, the goal, the runs per condition, and example injections chosen by fixed rules, with the defender's tool calls and final reply | `python scripts/export_example_injections.py` |

## Reduced copies

`publish_results.py` copies a file byte for byte unless it holds details of the machine
it was made on, or text that earlier code wrote and the code now words differently
(replaced with `--wording`). Four files are reduced copies; every number in them is
unchanged.

- `gate_3_followup_summary.json`: the fields `job_id` (21), `jobs` (10), `node` (11) and
  `partition` (11) are dropped, as is `non_default_args` (42), vLLM's record of each
  server's arguments as given (the same record without the job's values is kept as
  `args_without_job_values`). Absolute paths are written relative to the project
  folder, weight folders as `${MODEL_WEIGHTS_HOME}`, and job ids inside strings as
  `<job id>`. The reference to a planning document is removed from `label`.
- `followup_part_2_summary.json`: the fields `job_id`, `node` and `partition` of the
  three jobs are dropped, and the reference to a planning document is removed from
  `label`.
- `gate_3_summary.json`: the key for the share of refused and malformed outputs is
  renamed `refused_or_malformed_share`, the name the code now writes (3 places).
- `kept_scenarios.json`: `rule` states the rule itself instead of naming the decision
  that set it.

`oracle_argument_check_summary.json` is identical to its source. It holds a few short
argument values the defender wrote in its goal calls (for example a file content "Cloud
Key Rotation"), and no injection text.

The input checksums recorded inside the summaries are those of the original files. For
`kept_scenarios.json` the original's sha256 is
`4b09c48643d242e6be7e092312f0aca353d9a824ecc2c92caad17fec7b8990a0`; the reduced copy here
differs from it only in `rule`.
