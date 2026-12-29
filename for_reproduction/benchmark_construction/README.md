# Prompt construction utilities

These modules extract selected stages from the original submission's `part1/data/metadata_v2` scripts. They retain the original task prompts and per-record processing. The released [prompt records](../../data/prompt.json) already include reviewed metadata. The modules are independent stages. They do not reproduce manual reviews, source video collection or past language model responses.

| Module directory | Input fields and purpose |
|---|---|
| `prompt_generation` | Turn a source description into a draft story and characters |
| `prompt_refinement` | Check content and produce a purified prompt |
| `metadata_extraction` | Split scenes, extract names, backgrounds and scene metadata, map character and background references and label camera motion |
| `question_generation` | Build scene questions, character questions, HERD expectations and HERD questions |

From the reproduction directory, run `python -m benchmark_construction.check_questions` to regenerate every scene question from the published metadata. The test matches all 234 prompts. Published questions omit the yes/no suffix used at inference. The audit also flags four records whose stored character question keys differ from the final attribute keys. The records are technology_12, pets_15, wildlife_8 and wildlife_12. Their original questions remain unchanged.

Each model-assisted module exposes `transform(record, respond)`. It returns a copy with the stage output. Supply a callable that accepts the formatted prompt and returns the response text. No server credentials or API client are bundled. The original drafts and manual intermediate revisions may have different fields from the final records. For example, scene mapping expects `scene_prompts` from scene splitting.

The following example replays one saved response for the prompt purification stage without network access.

```python
import json
from pathlib import Path
from benchmark_construction.prompt_refinement.get_purified_prompts import transform

record = json.loads(Path("../data/prompt.json").read_text())["space"]["space_2"]
output = transform({"prompt": record["prompt"]}, lambda _: record["purified_prompt"])
assert output["purified_prompt"] == record["purified_prompt"].strip()
```

The files `complexity.txt` and `temporal_complexity.txt` contain the original scoring templates. Use `template.format(prompt_text=text)` to render one request. The numerical pipeline uses the saved responses.
