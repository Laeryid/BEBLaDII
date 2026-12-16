# Plan E v2 — Trilingual Instruction-KB Dataset (`plan_e_instruction_kb_v2.parquet`)

- **Rows:** `48,000` (`4.45 MB`, zstd-compressed Parquet)
- **Languages:** RU (`18,977`), EN (`18,759`), CS (`10,264`)
- **Eval Leakage Audit:** `0` leaks (strictly disjoint from `assistant_kb_suite` and `§5 Mini-Benchmark`)
- **Schema:** `id`, `category`, `lang`, `prompt`, `docs_json`, `answer`, `is_abstain`, `source`

## Category Breakdown
- `dynamic_json_tool`: `3,840`
- `hard_abstention`: `9,120`
- `paraphrase_colloquial`: `4,800`
- `policy_multi_doc`: `9,600`
- `prompt_injection_kb`: `3,360`
- `sop_multistep`: `12,000`
- `version_conflict`: `5,280`
