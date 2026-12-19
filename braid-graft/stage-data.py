"""Cache the repeat task's small public dataset on the network-enabled login node."""
import json
import os
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

root = Path(os.environ['GRAFT_ROOT'])
manifest = root / 'results' / 'dataset.json'
dataset_id = 'NeelNanda/pile-10k'
revision = (json.loads(manifest.read_text())['revision'] if manifest.exists()
            else HfApi().dataset_info(dataset_id).sha)
dataset = load_dataset(dataset_id, revision=revision, split='train')
assert len(dataset) == 10000 and 'text' in dataset.column_names
record = {
    'dataset_id': dataset_id,
    'revision': revision,
    'split': 'train',
    'rows': len(dataset),
    'fingerprint': dataset._fingerprint,
    'cache_files': dataset.cache_files,
}
manifest.write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2))
