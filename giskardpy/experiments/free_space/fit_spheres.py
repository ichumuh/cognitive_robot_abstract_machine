"""
Fits spheres to the links of the right arm and keeps them in arm_spheres.json.

The fitting is read from the branch `sphere-approximation`, which is not merged here.
"""
import json, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
sys.argv = ["fit_spheres.py", "wall", "0"]
import numpy as np, trimesh
from scenes import pr2_world
import semantic_digital_twin.spatial_computations as package

COUNTS = {"r_shoulder_pan_link": 5, "r_shoulder_lift_link": 4, "r_upper_arm_link": 8, "r_elbow_flex_link": 3,
          "r_forearm_roll_link": 3, "r_forearm_link": 6, "r_wrist_flex_link": 2, "r_gripper_palm_link": 4,
          "r_gripper_r_finger_link": 2, "r_gripper_l_finger_link": 2, "r_gripper_r_finger_tip_link": 1,
          "r_gripper_l_finger_tip_link": 1}

folder = Path(tempfile.mkdtemp())
source = "semantic_digital_twin/src/semantic_digital_twin/spatial_computations/"
for name in ("exceptions.py", "sphere_approximation.py"):
    text = subprocess.run(["git", "show", f"sphere-approximation:./{name}"], cwd=Path(package.__file__).parent,
                          check=True, capture_output=True, text=True).stdout
    (folder / name).write_text(text)
package.__path__.insert(0, str(folder))
# the exceptions of this checkout are already imported, and do not have those of the fitting
sys.modules.pop(f"{package.__name__}.exceptions", None)
from semantic_digital_twin.spatial_computations.sphere_approximation import SphereApproximation, SphereApproximationFocus

world, result = pr2_world([]), {}
for name, count in COUNTS.items():
    body = world.get_body_by_name(name)
    meshes = []
    for shape in body.collision.shapes:
        mesh = shape.mesh.copy()
        mesh.apply_transform(shape.origin.to_np())
        meshes.append(mesh)
    hull = trimesh.util.concatenate(meshes).convex_hull
    fit = SphereApproximation(shape=SimpleNamespace(mesh=hull), sphere_count=count,
                              loss_weights=SphereApproximationFocus.VOLUME.value).compute_sphere_set()
    surface = trimesh.sample.sample_surface(hull, 4000, seed=0)[0]
    depth = (np.linalg.norm(surface[:, None] - fit.centers[None], axis=2) - fit.radii[None]).min(1)
    outside = trimesh.proximity.signed_distance(hull, np.concatenate([c + r * trimesh.creation.icosphere(subdivisions=2).vertices for c, r in zip(fit.centers, fit.radii)]))
    print(f"{name:30} {count} spheres, uncovered up to {1000 * max(depth.max(), 0):.0f} mm, reach out up to {1000 * max(-outside.min(), 0):.0f} mm")
    result[name] = [[*map(float, c.round(5)), float(round(r, 5))] for c, r in zip(fit.centers, fit.radii)]
Path(__file__).with_name("arm_spheres.json").write_text(json.dumps(result, indent=1))
print(sum(COUNTS.values()), "spheres")
