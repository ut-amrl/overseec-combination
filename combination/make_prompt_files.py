"""Generate OVerSeeC's class list + costmap function ONCE for a fixed prompt.

Run in the OVerSeeC environment, from the directory containing the overseec repo, with
OVerSeeC's vLLM server running (modules/llm/vllm_server.py):

  python make_prompt_files.py --server http://127.0.0.1:18057/generate \
      --llm Qwen2.5-Coder-14B-Instruct --out combination/prompt
Writes classes.json (TASK 1), generated_costmap.py (TASK 3), raw_llm_output.txt and
prompt.json (prompt text, LLM, server). The LLM samples at temperature 0.2, so a rerun can
differ: generate once, review, and reuse these files for every scene and backend.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

PAPER_PROMPT = ("I prefer roads and established trails, with grasslands and open areas as the next "
                "preferred terrain. Areas including quarries, water bodies, and dense vegetation are lethal.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", required=True)
    p.add_argument("--llm", required=True, help="Model the server runs (recorded only)")
    p.add_argument("--prompt", default=PAPER_PROMPT)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    from overseec.modules.llm import vllm_client
    vllm_client.SERVER_URL = args.server
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        classes = vllm_client.overseec_query_llm(args.prompt, str(out / "generated_costmap.py"))
    (out / "raw_llm_output.txt").write_text(captured.getvalue())
    (out / "classes.json").write_text(json.dumps(classes, indent=2) + "\n")
    (out / "prompt.json").write_text(json.dumps({"prompt": args.prompt, "llm": args.llm, "server": args.server,
                                                 "temperature": 0.2, "source": "overseec modules/llm/vllm_client.py"},
                                                indent=2) + "\n")
    print(f"{len(classes)} classes: {', '.join(classes)}\nwrote {out}")


if __name__ == "__main__":
    main()
