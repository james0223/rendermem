"""Construct a scene's object list and render query-dependent evidence."""

import hashlib
import warnings
from collections import defaultdict
from contextlib import contextmanager

from PIL import Image

from .rendering import (
    degrade_rendered_images,
    get_cam_sphere,
    get_camera_source_to_target,
    get_k_uniform_cameras,
    get_obj_sphere,
)


def scene_source(split, scene_id, houses):
    # The QA file stores train-set indices for ProcTHOR and Unity names elsewhere.
    return houses["train"][int(scene_id)] if split == "proc_vis" else scene_id


def observed_objects(metadata, names, seed, perturb):
    """Number every instance in simulator order before applying the observation mask."""
    known = set(names)
    objects = {}
    counters = defaultdict(int)
    for obj in metadata:
        raw_id = obj["objectId"]
        category = raw_id.split("|", 1)[0]
        name = f"{category}_{counters[category]}"
        counters[category] += 1
        if name not in known:
            continue
        offset = int(hashlib.md5(raw_id.encode("utf-8")).hexdigest()[:8], 16)
        sphere = get_obj_sphere(
            obj["axisAlignedBoundingBox"]["cornerPoints"],
            std=perturb,
            seed=(seed + offset) % (2**32),
            radius_noise=True,
        )
        objects[name] = (raw_id, sphere)
    missing = known.difference(objects)
    if not objects:
        raise RuntimeError("No benchmark objects matched. Check the simulator and scene version.")
    if missing:
        warnings.warn(f"Using the objects present in the scene. Unmatched IDs: {sorted(missing)}")
    return objects


@contextmanager
def open_scene(source, object_ids, options):
    from ai2thor.controller import Controller
    from ai2thor.platform import CloudRendering

    controller = Controller(
        scene=source,
        agentMode="default",
        visibilityDistance=1.5,
        gridSize=0.25,
        snapToGrid=True,
        rotateStepDegrees=90,
        renderDepthImage=False,
        renderInstanceSegmentation=False,
        width=386,
        height=386,
        fieldOfView=60,
        platform=CloudRendering,
        gpu_device=options.render_gpu,
        makeAgentsVisible=False,
    )
    try:
        controller.step(
            action="AddThirdPartyCamera",
            position=dict(x=0, y=0, z=0),
            rotation=dict(x=0, y=0, z=0),
            fieldOfView=60,
            raise_for_failure=True,
        )
        objects = observed_objects(
            controller.last_event.metadata["objects"], object_ids, options.seed, options.perturb
        )
        yield Scene(controller, objects, options)
    finally:
        controller.stop()


class Scene:
    def __init__(self, controller, objects, options):
        self.controller = controller
        self.objects = objects
        self.options = options

    def frame(self, camera):
        event = self.controller.step(
            action="UpdateThirdPartyCamera",
            thirdPartyCameraId=0,
            position=camera["position"],
            rotation=camera["rotation"],
            fieldOfView=60,
            raise_for_failure=True,
        )
        rgb = event.third_party_camera_frames[0][..., :3]
        # The original controller resets the image-noise seed for every frame.
        image = degrade_rendered_images(
            [rgb],
            blur_level=self.options.blur,
            apply_ghost=self.options.ghost,
            ghost_shift_px=40,
            ghost_opacity=0.5,
            seed=self.options.seed,
        )[0]
        return Image.fromarray(image)

    def surround(self, targets):
        sphere = get_cam_sphere([self.objects[obj][1] for obj in targets], cam_scale=1.0)
        poses = get_k_uniform_cameras(sphere, K=8, fov_deg=60, aspect=1.0, elev_deg=30)
        return [self.frame(pose) for pose in poses]

    def set_source(self, action, raw_id):
        event = self.controller.step(action=action, objectId=raw_id)
        if not event.metadata["lastActionSuccess"]:
            warnings.warn(f"{action} failed for {raw_id}: {event.metadata['errorMessage']}")

    def directional(self, source, target):
        raw, sphere = self.objects[source]
        # Hide the source during exposure to prevent self-occlusion.
        self.set_source("DisableObject", raw)
        try:
            pose = get_camera_source_to_target(sphere, self.objects[target][1])
            return [self.frame(pose)]
        finally:
            self.set_source("EnableObject", raw)
