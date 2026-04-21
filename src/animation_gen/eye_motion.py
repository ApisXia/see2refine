import bpy
import math


class EyeMotion(object):
    def __init__(self, model_path, model_name):
        # Set Blender logging level to suppress verbose output
        import logging

        logging.getLogger("bpy").setLevel(logging.ERROR)

        # load model
        self.model_path = model_path
        self.all_obj_name = model_name
        self.eHMI_obj_name = "Eye"
        # self.car_obj_name = "Car"

        self._load()

        # Set eye objects
        self.left_eye_name = "eye_L"
        self.right_eye_name = "eye_R"

        # basic setting
        self.radius_range = [90, 30]  # not rotate to the very edge
        self.angle_range = [0, 360]
        self.default_fps = 24

        # Enable GPU rendering
        bpy.context.scene.cycles.device = "GPU"
        bpy.context.preferences.addons["cycles"].preferences.compute_device_type = (
            "CUDA"  # or 'CUDA' for NVIDIA GPUS and 'OPENCL' for AMD GPUs
        )
        bpy.context.scene.cycles.samples = 1
        bpy.context.preferences.addons["cycles"].preferences.get_devices()

        # Print available devices (disabled for batch processing)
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

        # the action list is a list of [angle, ratio, speed]
        # For translation, -y is forward, +y is backward; -x is left, +x is right
        # For eye rotation, x from 90 to 0 means from center of eye to the boundary of eye;
        #                   y from 0 to 360 means from looking down and rotate clockwise;

        # Set frame rate to 4 fps (maintain same total duration)
        bpy.context.scene.render.fps = 4

        # Set frame step to 6 (render only 1 frame out of every 6)
        bpy.context.scene.frame_step = 6

        # add the first frame
        self.eye_rotation([0, 0], start_frame)
        bpy.context.scene.frame_start = 0

        current_frame = start_frame

        for i in range(len(action_list)):
            # Convert seconds to frames using fps
            action_seconds = action_list[i]["speed"]
            action_frame = math.ceil(action_seconds * self.default_fps)
            current_position = [action_list[i]["angle"], action_list[i]["distance"]]
            current_frame += action_frame

            # set eye rotation animation
            self.eye_rotation(angles_list=current_position, frame=current_frame)

        # set the end frame for the animation timeline
        bpy.context.scene.frame_end = current_frame + extra_frame
        # print("Total frames: ", current_frame + extra_frame)

        # skip rendering
        if skip_render:
            return

        # set camera resolution
        # bpy.context.scene.render.resolution_x = 1920
        # bpy.context.scene.render.resolution_y = 1080

        # render the animation
        bpy.context.scene.render.image_settings.file_format = "FFMPEG"
        bpy.context.scene.render.ffmpeg.format = "MPEG4"
        bpy.context.scene.render.filepath = saving_path

        # Render animation
        bpy.ops.render.render(animation=True)

    def eye_rotation(self, angles_list, frame):
        angle, ratio = angles_list

        # set the frame
        bpy.context.scene.frame_set(frame)

        # Format inputs
        y_angle = math.radians(angle)
        x_angle = math.radians(
            (1 - ratio) * self.radius_range[0] + ratio * self.radius_range[1]
        )

        # Update rotation for left eye
        left_eye = bpy.data.objects.get(self.left_eye_name)
        right_eye = bpy.data.objects.get(self.right_eye_name)
        if left_eye and right_eye:
            left_eye.rotation_mode = "XYZ"
            left_eye.rotation_euler = (x_angle, y_angle, 0)
            left_eye.keyframe_insert(data_path="rotation_euler")
            right_eye.rotation_mode = "XYZ"
            right_eye.rotation_euler = (x_angle, y_angle, 0)
            right_eye.keyframe_insert(data_path="rotation_euler")
        else:
            print("Eye objects not found.")

    """ Loading settings """

    def _load(self):
        # load model
        bpy.ops.wm.open_mainfile(filepath=self.model_path)

        # set the object needed
        self.all_obj = bpy.data.objects.get(self.all_obj_name)
        self.eHMI_obj = bpy.data.objects.get(self.eHMI_obj_name)
        # self.car_obj = bpy.data.objects.get(self.car_obj_name)

        # print whether all objects are loaded
        if not self.all_obj:
            print(f"Object {self.all_obj_name} not found.")
        if not self.eHMI_obj:
            print(f"Object {self.eHMI_obj_name} not found.")
        # if not self.car_obj:
        #     print(f"Object {self.car_obj_name} not found.")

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
    eye_motion = EyeMotion(
        "blender/scene_eyes_av.blend",
        model_name="Car_with_Eye",
    )

    # scenario_03_time_01
    action_list = [
        {"angle": 210, "distance": 0.7, "speed": 1.2},
        {"angle": 210, "distance": 0.5, "speed": 0.6},
        {"angle": 210, "distance": 0.6, "speed": 0.5},
        {"angle": 210, "distance": 0.3, "speed": 0.7},
        {"angle": 180, "distance": 0.2, "speed": 0.8},
        {"angle": 0, "distance": 0.0, "speed": 1.0},
    ]

    direction = "1 o'clock"  # could be 1, 2, ..., 12 o'clock, mappintg to 1, 2, ..., 12
    safety_level = "critical_safety"  # could be "critical_safety", "moderate_safety", "routine_safety", mapping to ""Close", "Medium", "Far"

    eye_motion.generate_animation(
        action_list,
        saving_path="out/test.mp4",
        direction=direction,
        safety_level=safety_level,
        start_frame=0,
    )
