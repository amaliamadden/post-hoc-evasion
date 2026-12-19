"""Cache only the small model's PyTorch weights and tokenizer; pin its revision."""
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

root = Path(os.environ['GRAFT_ROOT'])
manifest = root / 'results' / 'model.json'
model_id = 'HuggingFaceTB/SmolLM2-135M-Instruct'
revision = json.loads(manifest.read_text())['revision'] if manifest.exists() else HfApi().model_info(model_id).sha
snapshot = snapshot_download(
    model_id,
    revision=revision,
    allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.*', '*.model', 'README.md'],
    max_workers=2,
)
data = {'model_id': model_id, 'revision': revision, 'snapshot': snapshot}
manifest.write_text(json.dumps(data, indent=2) + '\n')
print(json.dumps(data, indent=2))
