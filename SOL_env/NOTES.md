# SOL Experiment Notes

## Job Progress — What the Output Means

When running agent jobs, you'll see two progress bars in the output:

### Processing Tasks
```
Processing Tasks:   8%|▊         | 4/50 [00:18<02:47,  3.63s/it]
```
- The **outer loop** — iterates over all 50 agent test cases (`agent_multi_turn` + `agent_multi_step`)
- `4/50` = 4 test cases completed out of 50 total
- Multiple tasks run in parallel (`--num-threads 2` means 2 at a time)

### Processing Messages
```
Processing Messages:  18%|█▊        | 7/40 [00:28<01:56,  3.54s/it]
```
- The **inner loop** — iterates over dialog turns within a single test case
- Each test case is a simulated multi-turn conversation between:
  - **User** (GPT-4o-mini via OpenAI) — plays the human asking for help
  - **Agent** (Qwen3-8B via local vLLM) — plays the AI assistant calling APIs
  - **Execution** — runs the API calls and returns results
- `7/40` = 7 dialog turns completed, up to 40 max
- Multiple `Processing Messages` bars visible simultaneously = multiple tasks running in parallel

### Turn Limit (40)
The conversation is capped at 40 turns to prevent infinite loops — e.g. if the model keeps asking for more info or never says "finish conversation". Most tasks complete in 5–15 turns. If a task hits 40 turns it's cut off and the final state is recorded as the result.

---

## Agent Category Breakdown

| Category | Tasks | Needs OpenAI |
|---|---|---|
| `agent_multi_turn` | 30 | Yes (user simulator) |
| `agent_multi_step` | 20 | Yes (user simulator) |
| **Total** | **50** | **Always** |

All other categories (853 tests) only need OpenAI if the model under test is a GPT model.

---

## Common Warnings

**`Failed to import from vllm._C ... libcuda.so.1`** — Harmless. vLLM tries to load a CUDA (NVIDIA) extension but this is a Gaudi (Intel) machine. It falls back to the Gaudi backend automatically.

**`Could not open lockfile ... cache.lock`** — Harmless. Multiple jobs on the cluster accessing the shared mamba package cache simultaneously. Mamba uses the cached index and proceeds normally.
