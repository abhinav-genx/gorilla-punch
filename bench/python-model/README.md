# Python coding model from Qwen3-4B

The script behind the website's section 7. It uses the Gorilla Punch 1.0.0 engine (the same code as the app, without the window) to record Python sessions, cut models with Extract, export them, and test them on HumanEval and MBPP.

We ran it on one NVIDIA L40S (48 GB) in 49 minutes. `results.json` has every number.

## Run

```
pip install torch transformers accelerate gguf pandas pyarrow huggingface_hub
python make_engine.py                 # copies the engine out of ../../gorilla_punch.py
mkdir data                            # HumanEval and MBPP as JSON lines:
python -c "from huggingface_hub import hf_hub_download as d; import pandas as p; \
p.read_parquet(d('openai/openai_humaneval','openai_humaneval/test-00000-of-00001.parquet',repo_type='dataset')).to_json('data/humaneval.jsonl',orient='records',lines=True); \
[p.read_parquet(d('google-research-datasets/mbpp',f'full/{s}-00000-of-00001.parquet',repo_type='dataset')).to_json(f'data/mbpp_{s}.jsonl',orient='records',lines=True) for s in ('train','test')]"
mkdir -p vendor && cp -r ../../vendor/llama_cpp vendor/   # the GGUF writer the app uses

export USE_HUB_KERNELS=0              # plain transformers layers, as in the app
python bench.py session               # answer and record the three sessions
python bench.py plans                 # sizes of every Extract plan
python bench.py sweep  --configs orig,app10:0,mbpp100:0,mbpp374:0,app10:20,app10:40,app10:60
python bench.py mbpp   --configs orig,mbpp374:0,mbpp100:0
python bench.py export --configs mbpp374:0 --formats hf,q4,q8 --models /tmp/models
python bench.py ggufeval --paths /tmp/models/mbpp374-0-q4
python bench.py speed  --paths Qwen/Qwen3-4B,/tmp/models/mbpp374-0-hf
python bench.py make   --configs mbpp374:0 --tasks tasks2.json
```

`--configs` takes `orig` or `session:expansion`, where the session is `app10` (the app's 10 built-in Python questions), `mbpp100` (the first 100 MBPP training tasks) or `mbpp374` (all 374). `--limit N` tests only the first N tasks.

The programs the models write are run on your computer. Run the benchmark on a machine you do not mind them running on.
