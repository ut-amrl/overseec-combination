"""Run OVerSeeC's own LLM step (vllm_client.overseec_query_llm, Qwen2.5-Coder-14B, T=0.2) offline for a new preference prompt."""
import json, sys, os, types
from pathlib import Path
prompt, out_dir = sys.argv[1], Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, "/scratch/tarunrav/overseec-work/overseec/modules/llm")
import vllm_client
from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen2.5-Coder-14B-Instruct", dtype="bfloat16", trust_remote_code=True,
          max_model_len=8192, gpu_memory_utilization=0.85)
sp = SamplingParams(temperature=0.2, max_tokens=2048, top_p=1.0, top_k=-1)
raw = {}
class Resp:
    def __init__(self, text): self.text = text
    def raise_for_status(self): pass
    def json(self): return [{"outputs": [{"text": self.text}]}]
def post(url, json=None):
    text = llm.generate(json["texts"], sampling_params=sp)[0].outputs[0].text
    raw["text"] = text
    return Resp(text)
vllm_client.requests = types.SimpleNamespace(post=post)
classes = vllm_client.overseec_query_llm(prompt, str(out_dir / "generated_costmap.py"))
(out_dir / "raw_llm_output.txt").write_text(raw["text"])
(out_dir / "classes.json").write_text(json.dumps(classes, indent=2))
(out_dir / "prompt.json").write_text(json.dumps({"prompt": prompt, "llm": "Qwen2.5-Coder-14B-Instruct", "temperature": 0.2,
    "source": "overseec modules/llm/vllm_client.py overseec_query_llm, run offline with vllm.LLM"}, indent=2))
print("DONE", classes)
