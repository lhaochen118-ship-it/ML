# Kaggle resource plan (updated after Wave 0)

Rule used: each account runs **at most 1 GPU job + 3 CPU jobs at once** (3 rather than 4, to avoid long queues).

| Scenario | Peak concurrency | Accounts needed |
|---|---|---|
| Full blueprint (all 4 directions, 19 jobs) | Wave 0: 8 CPU. Wave 2: 3 GPU (PRISM P3 staggered) | **3** (3 GPU + 9 CPU slots ≥ 3 GPU + 8 CPU) |
| **After Wave 0 gates (DICE + MIRAGE only, 8 jobs left)** | Wave 1: 2 CPU (D2, M2). Wave 2: 2 GPU (D3, M3). Wave 3: 2 GPU (D4, M4) | **2** (1 per direction) |

Remaining planned compute: CPU 5+6+5 (DICE) + 4+6+6 (MIRAGE) = 32 CPUh, GPU 1+2+1+2+2 = 8 GPUh.
Measured Wave 0 runtimes were seconds, not hours, so the planned figures are upper bounds.

Account assignment (original plan; the actual assignment is in the next section and in experiment_manifest.json):
* **Account A → DICE**: D2 (GPU optional) → D3 (GPU) → D4 (GPU)
* **Account B → MIRAGE**: M2 (CPU) → M3 (GPU) → M4 (GPU)

## How to push a job
```bash
pip install kaggle                         # credentials: ~/.kaggle/kaggle.json of the account (never commit it)
python kaggle/build_kernel.py --job M2 --user <kaggle_user_B> \
       --cmd "python MIRAGE/scripts/<m2_script>.py --out /kaggle/working/MIRAGE"
kaggle kernels push -p kaggle/build/research-v1-m2
kaggle kernels status <kaggle_user_B>/research-v1-m2
kaggle kernels output <kaggle_user_B>/research-v1-m2 -p MIRAGE/outputs/
```
Each kernel embeds the code, so it needs no repo access. It records the commit hash in run metadata.
Network: the session uses the cloud environment "ML" (allows kaggle.com, api.kaggle.com, www.kaggle.com, www.kaggleusercontent.com).

## Experience from the actual run (2026-12-12/13)
* Accounts used: caohuyen74 and duckzuykobip, with no queueing. nhannguyen24 was busy with another project
  (`req-r0x` kernels) and queued for more than 75 minutes, so the jobs were moved. Check
  `kaggle kernels list --mine --sort-by dateRun` before assigning a job.
* Tokens (`KGAT_...`) go in `~/.kaggle/tokens/<user>` (chmod 600), are used via `KAGGLE_API_TOKEN` and are never
  committed. Downloading kernel outputs needs the host `www.kaggleusercontent.com`.
* Helpers: `kpush.sh` (build + push), `kwait.sh` (background polling every 120 s), `kget.sh` (download outputs).
* All jobs ran on CPU (0 GPU-hours). Measured runtimes: 8–54 minutes per kernel.
* The M3 copies queued on nhannguyen24 completed later and reproduced the official results bit for bit (600/600 rows).
* Kaggle image: Python 3.13.18, LightGBM 4.6.0, 4 CPUs.
