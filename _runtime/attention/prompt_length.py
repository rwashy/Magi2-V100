"""Use the same local chat template and tokenizer as the streaming encoder."""
from pathlib import Path
import sys,os
def rows(text):
    root=Path(__file__).resolve().parent.parent
    paths=sys.path[:]
    try:
        sys.path[:0]=[str(root/'av/deps'),str(root/'av')]
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
        from upstream.text import _tokens
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(Path(os.environ['MAGI_AV_TOKENIZER']),local_files_only=True,trust_remote_code=False)
        ids,begin=_tokens(tokenizer,text)
        return ids.size(-1)-begin
    finally:
        sys.path[:]=paths
