# NemoChonk-Nano-95B GPU Reference Kit (Colab / H100 / H200)

This self-contained kit dumps independent ground-truth outputs from **Mistral's official vLLM fork** (or any upstream GPU runtime) on 8 fixed prompts (2 short, 4 ~256 tokens, 2 ~2K tokens) for comparison against our 4-chip Blackhole engine (`nemochonk_tt`) and our standalone CPU reference (`nemochonk_ref.py`).

## Files
- `prompts.json` — 8 fixed prompts with exact Tekken v15 token IDs (`prompt_ids`) and plain-text / chat metadata.
- `run_gpu_ref.py` — Runs the 8 prompts on GPU (1x H100 80GB or H200 141GB), dumping:
  1. Last-position full-vocab FP32 logits (`[262144]`) for each prompt.
  2. Per-MoE-layer (28 layers) top-10 routed expert IDs at the last prompt position (via forward hooks on router gates when available).
  3. 128-token greedy continuation (`temperature=0.0`, stop at `EOS=2`) for each prompt.
- `compare_gpu_ref.py` — Compares the resulting `gpu_ref_outputs.pt` against our 4-chip device outputs and/or CPU `nemochonk_ref.py` outputs (reporting logit PCC, KL, max_abs, top-1/top-5 match, per-layer routing agreement, and first greedy token divergence with GPU ref top-2 margin).

## How to Run on a GPU (e.g. Colab H100 / H200)
1. Install Mistral's NemoChonk vLLM fork per the model card (`mistralai/NemoChonk-Nano-95B-A7B-Preview` README):
   ```bash
   # Use the exact vLLM fork & mistral_common version specified in the model card
   pip install torch transformers mistral-common
   ```
2. Run the reference dump:
   ```bash
   python run_gpu_ref.py \
     --model mistralai/NemoChonk-Nano-95B-A7B-Preview \
     --prompts prompts.json \
     --out gpu_ref_outputs.pt \
     --max-new-tokens 128
   ```
3. Copy `gpu_ref_outputs.pt` back to `tt-quietbox` under `/home/ttuser/work/scratch/gpu_ref_outputs.pt` and run:
   ```bash
   /home/ttuser/work/venvs/ref-cpu/bin/python compare_gpu_ref.py \
     --gpu-ref /home/ttuser/work/scratch/gpu_ref_outputs.pt \
     --device-out /home/ttuser/work/nemochonk/gpu_reference_kit/device_outputs.pt
   ```
