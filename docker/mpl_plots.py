"""Drop-in replacement for utils/plots.py that renders with matplotlib (Agg) instead of mayavi.

mayavi 4.7 (imported by utils/plots.py) no longer builds for this Python/numpy, and it is only
used to draw the grasp images written to TensorBoard (and test.py --display). docker/mfg_compat.py
registers this module as ``utils.plots`` before the model is imported.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_scene_w_grasps(list_obj_verts, list_obj_faces, list_obj_handverts, list_obj_handfaces):
    fig = plt.figure(figsize=(6.4, 4.8), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    for verts, faces in zip(list_obj_verts, list_obj_faces):
        verts = np.asarray(verts)
        ax.plot_trisurf(verts[:, 0], verts[:, 1], verts[:, 2], triangles=np.asarray(faces),
                        color=(1, 0, 0, 0.5), linewidth=0)
    for verts, faces in zip(list_obj_handverts, list_obj_handfaces):
        verts = np.asarray(verts)
        ax.plot_trisurf(verts[:, 0], verts[:, 1], verts[:, 2], triangles=np.asarray(faces),
                        color=(0, 0, 1, 1), linewidth=0)
    ax.view_init(elev=30, azim=-90)
    ax.set_axis_off()
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(height, width, 3)
    plt.close(fig)
    return image.copy()
