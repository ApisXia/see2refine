import bpy
import math
import numpy as np
from bisect import bisect_right


class LightBarMotion(object):
    def __init__(self, model_path, model_name):
        # Set Blender logging level to suppress verbose output
        import logging

        logging.getLogger("bpy").setLevel(logging.ERROR)

        # load model
        self.model_path = model_path
        self.model_name = model_name
        self.LightMask_img_name = "LightMask"
        self.light_mask_img = None
        # self.car_obj_name = "Car"

        self._load()

        # basic setting
        self.default_fps = 24

        # Enable GPU rendering
        bpy.context.scene.cycles.device = "GPU"
        bpy.context.preferences.addons["cycles"].preferences.compute_device_type = (
            "CUDA"  # or 'CUDA' for NVIDIA GPUS and 'OPENCL' for AMD GPUs
        )
        bpy.context.scene.cycles.samples = 1
        bpy.context.preferences.addons["cycles"].preferences.get_devices()

        # Print available devices
        # for device in bpy.context.preferences.addons["cycles"].preferences.devices:
        #     print(device.name, device.type, device.use)

    def generate_animation(
        self,
        action_list,
        saving_path,
        direction,
        safety_level,
        start_frame=0,
        extra_frame=12,
        skip_render=False,
    ):
        # Camera mapping logic
        # Direction mapping: Parse direction string (e.g., "5 o'clock" -> 5)
        if "o'clock" in direction:
            direction_num = int(direction.split()[0])
        else:
            raise ValueError("Direction should be in the format 'X o'clock'")

        # Safety level mapping
        safety_mapping = {
            "critical_safety": "Close",
            "moderate_safety": "Medium",
            "routine_safety": "Far",
        }
        distance = safety_mapping.get(safety_level, "Far")

        # Generate camera name
        camera_name = f"Cam_{distance}_{direction_num:02d}"

        # Set active camera
        camera_obj = bpy.data.objects.get(camera_name)
        if camera_obj:
            bpy.context.scene.camera = camera_obj
            print(f"Using camera: {camera_name}")
        else:
            raise ValueError(f"Camera {camera_name} not found in the scene.")

        # Set frame rate to 4 fps (maintain same total duration)
        bpy.context.scene.render.fps = 4

        # Set frame step to 6 (render only 1 frame out of every 6)
        bpy.context.scene.frame_step = 6

        bpy.context.scene.frame_start = start_frame
        current_frame = start_frame

        default_light_status = "0" * 16
        if action_list:
            default_light_status = action_list[0].get(
                "light_status", default_light_status
            )

        frame_schedule = {current_frame: default_light_status}
        frame_sequence = [current_frame]

        for action in action_list:
            action_seconds = action.get("speed", 0.0)
            action_frame = max(1, math.ceil(action_seconds * self.default_fps))
            current_frame += action_frame

            light_status = action.get("light_status", default_light_status)
            frame_schedule[current_frame] = light_status
            frame_sequence.append(current_frame)

        bpy.context.scene.frame_end = current_frame + extra_frame
        bpy.context.scene.frame_set(frame_sequence[0])
        self._update_light_mask(frame_schedule[frame_sequence[0]])

        # Prepare handler to update light mask per frame
        def lightbar_frame_handler(scene, depsgraph=None):
            frame = scene.frame_current
            idx = bisect_right(frame_sequence, frame) - 1
            if idx < 0:
                return
            status = frame_schedule[frame_sequence[idx]]
            self._update_light_mask(status)

        # print("Total frames: ", current_frame + extra_frame)

        handler = None

        # skip rendering
        if skip_render:
            return

        # register handler for frame updates
        handler = lightbar_frame_handler
        bpy.app.handlers.frame_change_pre.append(handler)

        try:
            # render the animation
            bpy.context.scene.render.image_settings.file_format = "FFMPEG"
            bpy.context.scene.render.ffmpeg.format = "MPEG4"
            bpy.context.scene.render.filepath = saving_path
            bpy.ops.render.render(animation=True)
        finally:
            if handler in bpy.app.handlers.frame_change_pre:
                bpy.app.handlers.frame_change_pre.remove(handler)

    def _update_light_mask(self, light_status):
        img = self.light_mask_img or bpy.data.images.get(self.LightMask_img_name)
        if img is None:
            raise ValueError(f"Image {self.LightMask_img_name} not found.")
        self.light_mask_img = img

        width = img.size[0]
        if width == 0 or not light_status:
            return

        # evenly distribute segments across the width
        edges = np.linspace(0, width, num=len(light_status) + 1, dtype=int)
        mask = np.zeros(width, dtype=np.float32)

        for idx, bit in enumerate(light_status):
            start = edges[idx]
            end = edges[idx + 1]
            if bit == "1":
                mask[start:end] = 1.0

        rgba = np.stack(
            [mask, mask, mask, np.ones(width, dtype=np.float32)],
            axis=1,
        )
        img.pixels = rgba.flatten()
        img.update()

    """ Loading settings """

    def _load(self):
        bpy.ops.wm.open_mainfile(filepath=self.model_path)
        self.light_mask_img = bpy.data.images.get(self.LightMask_img_name)
        if not self.light_mask_img:
            raise ValueError(f"Image {self.LightMask_img_name} not found in the scene.")

    def cleanup(self):
        """Clean up Blender resources and GPU memory"""
        # Force GPU memory cleanup first
        try:
            # Clear GPU cache and free VRAM
            import gc

            gc.collect()

            # Clear render buffers and GPU textures
            bpy.ops.render.render(animation=False, write_still=False)

            # Clear GPU device cache if available
            if hasattr(bpy.context.scene.cycles, "device"):
                # Reset GPU device to clear memory
                bpy.context.scene.cycles.device = "CPU"
                bpy.context.scene.cycles.device = "GPU"

        except Exception as e:
            print(f"GPU cleanup warning: {e}")

        # Clear all objects
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete()

        # Clear all materials
        for material in bpy.data.materials:
            bpy.data.materials.remove(material)

        # Clear all meshes
        for mesh in bpy.data.meshes:
            bpy.data.meshes.remove(mesh)

        # Clear all collections
        for collection in bpy.data.collections:
            bpy.data.collections.remove(collection)

        # Clear all scenes except the default one
        for scene in bpy.data.scenes:
            if scene != bpy.context.scene:
                bpy.data.scenes.remove(scene)

        # Final GPU memory cleanup
        try:
            import gc

            gc.collect()
        except Exception:
            pass


if __name__ == "__main__":
    light_motion = LightBarMotion(
        "blender/scene_lightbar_robot.blend",
        model_name="Car_with_LightBar",
    )

    action_list = [
        {
            "light_status": "1000000000000000",
            "speed": 0.1,
        },
        {
            "light_status": "0100000000000000",
            "speed": 0.1,
        },
        {
            "light_status": "0010000000000000",
            "speed": 0.1,
        },
        {
            "light_status": "0001000000000000",
            "speed": 0.1,
        },
        {
            "light_status": "0000100000000000",
            "speed": 0.1,
        },
        {
            "light_status": "0000010000000000",
            "speed": 0.1,
        },
        {
            "light_status": "0000001000000000",
            "speed": 0.1,
        },
        {
            "light_status": "0000000100000000",
            "speed": 0.1,
        },
        {
            "light_status": "0000000010000000",
            "speed": 0.1,
        },
        {
            "light_status": "0000000001000000",
            "speed": 0.1,
        },
        {
            "light_status": "0000000000100000",
            "speed": 0.1,
        },
        {
            "light_status": "0000000000010000",
            "speed": 0.1,
        },
        {
            "light_status": "0000000000001000",
            "speed": 0.1,
        },
        {
            "light_status": "0000000000000100",
            "speed": 0.1,
        },
        {
            "light_status": "0000000000000010",
            "speed": 0.1,
        },
        {
            "light_status": "0000000000000001",
            "speed": 0.1,
        },
    ]

    direction = "12 o'clock"
    safety_level = "critical_safety"

    light_motion.generate_animation(
        action_list=action_list,
        saving_path="out/test.mp4",
        direction=direction,
        safety_level=safety_level,
        start_frame=0,
    )
