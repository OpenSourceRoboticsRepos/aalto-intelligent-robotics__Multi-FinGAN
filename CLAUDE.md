# CLAUDE.md

## What this is

Multi-FinGAN (Lundell et al., ICRA 2021): a generative model that samples multi-finger
(Barrett hand) grasps from a single RGB image of one object. A ResNet-50 encoder predicts grasp
types (7 Barrett taxonomy classes), a generator predicts a 6D pose and finger configuration
per sampled approach rotation, and a parameter-free differentiable Barrett kinematics layer
closes the fingers onto the object. Training uses classification, contact, interpenetration,
orientation and Wasserstein-discriminator losses against GraspIt! grasps on YCB objects; input
images are rendered on the fly with Kaolin's Neural Mesh Renderer.

## Layout

- `train.py`: training loop (`options/train_options.py`: batch 100, 400+400 epochs, lr 1e-4).
- `test.py`: simulation experiment of the paper (Section V-B): `--graspit` re-evaluates the
  released GraspIt! grasps; otherwise loads a trained model (`--checkpoint_dir_load`) and samples
  `--num_grasps_to_sample` grasps from `--num_viewpoints_per_object_test` rendered views per
  object. Writes per-grasp CSVs (contacts, intersection volume in m^3, epsilon quality, timings).
- `models/multi_fingan.py`: losses, finger refinement, D; `networks/`; `datasets/` (YCB training
  objects 18 train / 3 val, `data/objects_in_YCB.npy`; EGAD! validation meshes for testing).
- `utils/`: kinematics/contacts/epsilon (`util.grasp_matrix`, `min_norm_vector_in_facet`),
  `plots.py` (mayavi, TensorBoard images only).
- External: `pytorch_barrett_hand_forward_kinematics_layer`, Kaolin v0.1 (NMR renderer only).
- No pretrained weights are released.

## Docker (replication)

- `Dockerfile`: builder stage on `pytorch/pytorch:1.10.0-cuda11.3-cudnn8-devel` packages only
  Kaolin v0.1's Neural Mesh Renderer (`docker/kaolin_nmr/`); runtime stage on the matching
  `-runtime` image (torch 1.10 / CUDA 11.3 for Ampere), pinned pip deps, Barrett layer at
  732a8b6, data baked in by `docker/fetch_data.sh` (Drive usercontent URLs).
- `docker/mfg_compat.py` + `docker/mpl_plots.py`: matplotlib stand-in for `utils/plots.py`.
- `docker/run_upstream.py train.py|test.py ...`: runs the upstream entry points with the shim.
- `docker/run_demo.sh` (default CMD): train (env `EPOCHS_NO_DECAY`/`EPOCHS_DECAY`), run test.py
  for GraspIt! and Multi-FinGAN on `TEST_SETS`, summarise with `docker/summarize.py` (Table I:
  top-10 epsilon / interpenetration per object, timing), print `[demo] RESULT: PASS|FAIL`.

```
docker build --progress=plain -t osrr/aalto-intelligent-robotics__multi-fingan:demo .
docker run --rm --gpus all --shm-size=8g --memory=20g osrr/aalto-intelligent-robotics__multi-fingan:demo
```

GPU required (NMR rendering and the model use CUDA).
