---
venue: ICRA
year: 2021
repo: aalto-intelligent-robotics__Multi-FinGAN
url: https://github.com/aalto-intelligent-robotics/Multi-FinGAN
commit: 3fa74e7
paper: "Multi-FinGAN: Generative Coarse-To-Fine Sampling of Multi-Finger Grasps"
languages: Python (PyTorch)
ros: none
upstream_docker: none
replication_files: "CLAUDE.md, Dockerfile, .dockerignore, docker/ (fetch_data.sh, kaolin_nmr/, mfg_compat.py, mpl_plots.py, run_upstream.py, summarize.py, run_demo.sh, results/)"
base_image: "pytorch/pytorch:1.10.0-cuda11.3-cudnn8-runtime (builder stage: -devel)"
gpu_required: "yes"
data: "downloaded (Google Drive: YCB meshes 490 MB, EGAD! validation meshes 7 MB, GraspIt! training grasps 4 MB, GraspIt! test grasps 0.4 MB; baked into the image)"
demo: "run_demo.sh: trains Multi-FinGAN (default 10+5 epochs, batch 50), runs the upstream test.py simulation experiment for the trained model and for the released GraspIt! grasps, and prints the paper's Table I metrics (top-10 epsilon, interpenetration, timing)"
run_command: "docker build -t osrr/aalto-intelligent-robotics__multi-fingan:demo . && docker run --rm --gpus all --shm-size=8g --memory=20g osrr/aalto-intelligent-robotics__multi-fingan:demo (full run: -e EPOCHS_NO_DECAY=150 -e EPOCHS_DECAY=150 -e NUM_VIEWS=2 -e TEST_SETS=\"egad ycb\" -v <out>:/out -e OUT_DIR=/out)"
result: success
result_detail: "Retrained 150+150 epochs at batch 50 (paper 400+400 at batch 100; 2.9 h on RTX 3080 Laptop) and ran test.py (2 views x 110 grasps per object): top-10 epsilon / interpenetration EGAD! 0.850 / 2.18 cm3 (paper 0.86 / 1.01), YCB 0.859 / 4.93 cm3 (paper 0.85 / 6.88); released GraspIt! grasps re-evaluated with the same code: EGAD! 0.554 / 1.73, YCB 0.479 / 3.87 (paper 0.75 / 1.03 and 0.75 / 2.63); generation + finger refinement 0.28 s per 110 grasps vs GraspIt! 29.9-32.8 s per object (authors' recorded times)"
fixes: "Drive download URLs return an HTML virus-scan page -> drive.usercontent URL with confirm=t (docker/fetch_data.sh); torch 1.5 has no Ampere kernels -> torch 1.10 + CUDA 11.3; Kaolin v0.1 does not build as a whole -> builder stage packages only its Neural Mesh Renderer from the v0.1 sources (docker/kaolin_nmr); expired NVIDIA apt key in the pytorch base images -> drop the CUDA apt source; mayavi does not build -> matplotlib stand-in for utils/plots.py; batch 100 runs out of GPU memory on 16 GB -> batch 50; test.py's joblib Parallel(n_jobs=24) needs > 23 GB RAM -> capped at 6 workers (docker/mfg_compat.py)"
image_size: 7.95 GB
build_minutes: 25
work_minutes: 290
date: "2026-12-17"
---

## Summary

Multi-FinGAN generates multi-finger (Barrett hand) grasps from a single RGB image of an object:
a ResNet-50 encoder predicts the grasp types (7 Barrett taxonomy classes), a generator predicts a
6D pose and finger configuration for each sampled approach rotation, and a differentiable
Barrett kinematics layer refines the fingers onto the object. It is trained against GraspIt!
grasps on YCB objects with classification, contact, interpenetration, orientation and
Wasserstein-discriminator losses, on images rendered with Kaolin's Neural Mesh Renderer. The
paper's claim (Table I) is that it samples grasps of higher quality than the GraspIt! simulated
annealing planner (top-10 epsilon 0.85-0.86 vs 0.75) with similar interpenetration, about 20-30
times faster.

No weights are released, so I retrained the model on the released data and ran the upstream
`test.py` simulation experiment. Because of the 4 GPU-hour budget the schedule was reduced to
150+150 epochs at batch 50 (paper: 400+400 at batch 100) and the evaluation to 2 viewpoints per
object (paper: 5). Multi-FinGAN reached top-10 epsilon 0.850 on EGAD! and 0.859 on YCB, matching
the paper (0.86 / 0.85). The interpenetration is 2.18 cm3 on EGAD! (paper 1.01) and 4.93 cm3 on
YCB (paper 6.88). The released GraspIt! grasps, re-evaluated with the same code, score lower than
the paper says (0.55 / 0.48 instead of 0.75), so the gap between the methods is larger here than
in the paper. The main claim (better quality than GraspIt!, much faster) reproduces.

## Repository

- `train.py`, `options/`: training (defaults batch 100, 400+400 epochs, lr 1e-4, generator
  updated every 5th iteration with gradient accumulation over 2 updates).
- `datasets/`: YCB training set, 21 objects from `data/objects_in_YCB.npy` (18 train, 3
  validation), 100 views per object rendered once at start (`--pregenerate_data`) with Kaolin
  v0.1's `NeuralMeshRenderer`; EGAD! dataset (49 validation meshes) for testing.
- `test.py`: the simulation experiment. `--graspit` re-evaluates the released GraspIt! grasps.
  Without it, it loads a trained model and samples `--num_grasps_to_sample` grasps for each of
  `--num_viewpoints_per_object_test` rendered views per object. It writes per-grasp CSVs:
  contacts, voxel (5 mm) intersection volume, epsilon quality (`util.grasp_matrix` +
  `min_norm_vector_in_facet`) and timings. It does not compute the Table I averages itself.
- The README's test commands are placeholders (`python test.py ...`), and the data scripts use
  dead Drive URLs.
- External code: `pytorch_barrett_hand_forward_kinematics_layer` (pinned at 732a8b6, as for
  DDGC) and Kaolin v0.1.

## Steps

1. Paper (arXiv 2012.09696): batch 100, lr 1e-4, 800 epochs (400 with linear decay), PyTorch
   1.5.1. Table I: for each object, 5 rendered views x 110 grasps; average epsilon and
   interpenetration of the 10 best grasps by epsilon. The baseline is the GraspIt! simulated
   annealing planner (75000 steps, about 360 candidates per object).
2. Data: the four upstream Drive files exist and are public (ycb_meshes.zip 490 MB, EGAD! meshes
   7 MB, training grasps 4 MB, test grasps 0.4 MB). `uc?export=download` returns an HTML page, so
   `docker/fetch_data.sh` uses `drive.usercontent.google.com/...&confirm=t` (as for DDGC). The
   YCB zip has 58 objects, but only the 21 training objects have the `textured_simplified.obj`
   meshes that `test.py` uses, so YCB is evaluated on 21 objects (the paper reports 33).
3. Kaolin v0.1 targets torch 1.2-1.4 and builds many CUDA/Cython extensions. The code uses only
   `kaolin.graphics.NeuralMeshRenderer` and `kaolin.graphics.nmr.util.get_points_from_angles`.
   The Dockerfile's builder stage (`pytorch:1.10.0-cuda11.3-cudnn8-devel`) clones Kaolin v0.1
   and packages only those modules plus the `rasterize_cuda` extension
   (`docker/kaolin_nmr/setup.py`, minimal `__init__` files), built for sm_61-sm_86. The wheel is
   installed in the runtime stage. The sources are unchanged, and the extension compiled on torch
   1.10 with deprecation warnings only.
4. First build failure: `NO_PUBKEY A4B469963BF863CC` for the NVIDIA CUDA apt repository in the
   pytorch base images. Fixed by removing that apt source before `apt-get update`.
5. mayavi (in `utils/plots.py`, used only for TensorBoard images) does not build;
   `docker/mfg_compat.py` registers `docker/mpl_plots.py` (matplotlib) as `utils.plots`.
   `docker/run_upstream.py` runs the unmodified `train.py` / `test.py` with this shim.
6. First smoke run: `CUDA out of memory` in a ResNet batchnorm at batch 100 (13.25 GiB already
   allocated on the 16 GB GPU). At batch 50 an epoch takes 28-30 s (36 iterations).
7. Second smoke run: training passed, but `test.py` was OOM-killed on its first object. Its
   intersection step uses `joblib.Parallel(n_jobs=24)`, every loky worker imports torch, and the
   container reached about 23 GB of RAM. `docker/mfg_compat.py` now caps `joblib.Parallel` at
   `MFG_JOBS` workers (default 6), and containers run with `--memory=20g`. The 1+1 epoch smoke
   test then passed: EGAD! 1 view, Multi-FinGAN epsilon 0.743 but interpenetration 50.6 cm3,
   which is expected for a nearly untrained model.
8. Sizing: about 29 s per epoch, and about 16-21 s to evaluate one view of 110 grasps (mostly
   trimesh voxel intersections). Full run: 150+150 epochs (37.5 % of the paper's epochs, same
   1:1 constant/decay split), then 2 views x 110 grasps per object on EGAD! (49 objects) and YCB
   (21 objects). Training took 06:23-09:17 (including pre-rendering and validation every 5
   epochs) and evaluation 09:17-10:06, 3.7 h in total.

## Result

Training (validation every 5 epochs on the 3 held-out YCB objects):

```
(V, epoch: 5,   time_to_val: 18s) g CE:0.378 g acc:0.901 g contact loss:4.576 g intersection loss:0.346 g orientation loss:0.941 g fake:0.078
(V, epoch: 150, time_to_val: 18s) g CE:0.504 g acc:0.903 g contact loss:2.741 g intersection loss:0.001 g orientation loss:0.219 g fake:0.444
(Tv, epoch: 300, it: 35/36) g CE:0.008 g acc:1.000 g contact loss:2.311 g intersection loss:0.122 g orientation loss:0.169 g fake:0.618 d real:0.051 d fake:-0.581 d gp:0.031
```

Summary (`docker/summarize.py`, also in `docker/results/summary.txt` with the per-grasp CSVs and
the training loss log):

```
[summary] graspit      egad: 49 objects, 980 grasps; top-10 avg epsilon 0.554 (paper 0.75), avg interpenetration 1.73 cm^3 (paper 1.03); planning time per object 29.88 s (paper 29.88 s)
[summary] multifin_gan egad: 49 objects, 10780 grasps; top-10 avg epsilon 0.850 (paper 0.86), avg interpenetration 2.18 cm^3 (paper 1.01); per viewpoint (110 grasps): generation 0.279 s, total incl. evaluation 16.38 s; grasps with epsilon>0: 92.5% (paper 1.28 s)
[summary] graspit      ycb : 21 objects, 420 grasps; top-10 avg epsilon 0.479 (paper 0.75), avg interpenetration 3.87 cm^3 (paper 2.63); planning time per object 31.27 s (paper 32.79 s)
[summary] multifin_gan ycb : 21 objects, 4620 grasps; top-10 avg epsilon 0.859 (paper 0.85), avg interpenetration 4.93 cm^3 (paper 6.88); per viewpoint (110 grasps): generation 0.279 s, total incl. evaluation 21.24 s; grasps with epsilon>0: 85.7% (paper 1.33 s)
[demo] RESULT: PASS
```

| Table I | GraspIt! YCB | GraspIt! EGAD! | Multi-FinGAN YCB | Multi-FinGAN EGAD! |
|---|---|---|---|---|
| epsilon, paper | 0.75 | 0.75 | 0.85 | 0.86 |
| epsilon, replication | 0.479 | 0.554 | 0.859 | 0.850 |
| interpenetration cm3, paper | 2.63 | 1.03 | 6.88 | 1.01 |
| interpenetration cm3, replication | 3.87 | 1.73 | 4.93 | 2.18 |
| grasp sampling s, paper | 32.79 | 29.88 | 1.33 | 1.28 |
| replication | 31.27 (recorded, 21 obj.) | 29.88 (recorded) | 0.28 (110 grasps) | 0.28 (110 grasps) |

Schedule: replication 150+150 epochs at batch 50 (≈ 10800 iterations), paper 400+400 at batch
100. Evaluation: replication 2 views x 110 grasps per object, paper 5 x 110. YCB: 21 objects,
paper 33.

### The three questions about the baseline and timing

- **The GraspIt! time of 29.88 s equal to the paper's** was not measured in this replication,
  and I did not copy it from the paper either. GraspIt! is not part of the code and was not
  run. `test.py --graspit` reads the authors' recorded planning time for each object from the
  released `test_data/egad_graspit_grasps/time.txt`, and `summarize.py` averages it. The mean of
  that file's 49 values is 29.88 s, the paper's number. For YCB, the mean of all 58 values in
  `ycb_graspit_grasps/time.txt` is 32.79 s, exactly the paper's value. The 31.27 s here is the
  mean over the 21 evaluated objects only. So the paper's GraspIt! times come from these files,
  and the baseline time column is the authors' measurement, not a reproduction.
- **The GraspIt! baseline** is the authors' released output of the GraspIt! simulated annealing
  planner: 20 grasps per object (pose, joints, and GraspIt!'s own epsilon/volume). I did not
  re-plan anything. `test.py --graspit` re-evaluates those grasps with the same Barrett layer,
  contact (9 mm), intersection (5 mm voxels) and epsilon code used for Multi-FinGAN, and
  `summarize.py` averages the top 10 by that recomputed epsilon. With this code I get 0.554 /
  0.479 instead of the paper's 0.75. The epsilon reported by GraspIt! in the files is about 0.07
  or lower (top 10), so the paper's 0.75 is not GraspIt!'s own metric either. I could not
  determine which further step or setting produced 0.75. One candidate: the paper says GraspIt!
  produced about 360 candidates per object, but only 20 per object are released.
- **Timing:** my 0.28 s is the time of `model.forward_G(False)` per view, as `test.py` measures
  it. That includes the network forward pass and the batched finger refinement of all 110 grasps
  (the "coarse-to-fine" step), so it covers generation plus refinement. It excludes the
  contact, intersection and epsilon evaluation, which takes 16-21 s per view here with 6 CPU
  workers. The paper's 1.28-1.33 s "grasp sampling" is in the same category, generation plus
  refinement, on an unspecified older GPU. Either way, sampling is 2-3 orders of magnitude
  faster than the 30 s GraspIt! planning time, but the evaluation step that ranks the grasps is
  not included in either figure.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/aalto-intelligent-robotics__Multi-FinGAN.git
cd aalto-intelligent-robotics__Multi-FinGAN
docker build --progress=plain -t osrr/aalto-intelligent-robotics__multi-fingan:demo .
# demo (~25 min): 10+5 epochs, then EGAD! evaluation (1 view x 110 grasps per object) of the model and the GraspIt! grasps
docker run --rm --gpus all --shm-size=8g --memory=20g osrr/aalto-intelligent-robotics__multi-fingan:demo
# replication run (~3.7 h on an RTX 3080 Laptop); <out> must be writable by uid 1000
docker run --rm --gpus all --shm-size=8g --memory=20g --memory-swap=20g -v <out>:/out -e OUT_DIR=/out \
  -e EPOCHS_NO_DECAY=150 -e EPOCHS_DECAY=150 -e NUM_VIEWS=2 -e TEST_SETS="egad ycb" \
  osrr/aalto-intelligent-robotics__multi-fingan:demo
```

Paper schedule: `-e EPOCHS_NO_DECAY=400 -e EPOCHS_DECAY=400 -e BATCH_SIZE=100 -e NUM_VIEWS=5`.
Batch 100 needs a GPU with more than 16 GB.

## Limitations / notes

- Reduced schedule: 300 epochs at batch 50 instead of 800 at batch 100, one seed (1). The
  generator uses gradient accumulation over 2 updates as released. A model trained on the
  paper's schedule may differ.
- Evaluation pooled 2 views x 110 grasps per object (220 grasps) instead of 5 x 110. Top-10
  averages over a smaller pool are, if anything, conservative for Multi-FinGAN.
- YCB is evaluated on 21 objects (those with simplified meshes in the released zip), which are
  also the training/validation objects. The paper's 33 includes held-out YCB objects. EGAD!
  objects are all novel.
- The GraspIt! baseline was not re-run (GraspIt! is not part of the code). Its quality is
  re-evaluated from the released 20 grasps per object and comes out lower than in the paper. Its
  time is the authors' recorded time. The real-robot experiment (Table III, Franka + Barrett
  hand) is not reproducible.
- The ImageNet weights of the ResNet-50 are re-initialised by `init_weights()` right after
  loading (same upstream behaviour as in DDGC); kept as released.
- The default demo settings (10+5 epochs, 1 view) were not run as such. I ran a 1+1 epoch smoke
  test with the same evaluation (PASS, about 32 min) and the
  full run above; the default views per object was lowered from 5 to 1 after the full run so that
  the demo stays short (5 views would take about 65 min for EGAD!).
- Changes are in docker/ only: Kaolin NMR packaged from v0.1 sources, matplotlib instead of
  mayavi, and joblib workers capped at 6 (upstream 24). No upstream file was modified.
- Cleanup: the image was removed. The pytorch 1.10 base layers were pulled by BuildKit and never
  appeared as tagged images, so `docker rmi` had nothing to remove. The builder-stage build cache
  was left, because only filter-based pruning could remove it, which the rules forbid.

## Review note (2026-12-17)

Kept as success. The main claims reproduce with a reduced schedule (37.5 % of the paper's epochs, at half the batch size):
- Multi-FinGAN's top-10 epsilon matches Table I on both test sets.
- Generation is about 100x faster than GraspIt!.

Open points:
- GraspIt! was not re-run. Its timings are the authors' recorded values from `time.txt`.
- Re-evaluating the released GraspIt! grasps gives epsilon 0.55/0.48, not the paper's 0.75. The cause is unexplained (possibly the paper used more candidates).
- EGAD! interpenetration is twice the paper's value.
- Single seed; 2 views per object instead of 5.
- The demo default (10+5 epochs, 1 view) was not itself run after the change. Only the 1+1 smoke test and the full run were.
