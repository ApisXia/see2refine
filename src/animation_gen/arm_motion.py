import bpy
import math


class ArmMotion(object):
    def __init__(self, model_path, model_name):
        # Set Blender logging level to suppress verbose output
        import logging

        logging.getLogger("bpy").setLevel(logging.ERROR)

        # load model
        self.model_path = model_path
        self.all_obj_name = model_name
        self.eHMI_obj_name = "Arm"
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

        # add the first frame
        self.control_arm_ankles([0, 0, 120, 0, "close"], start_frame)
        bpy.context.scene.frame_start = 0

        current_frame = start_frame

        for i in range(len(action_list)):
            # Convert seconds to frames using fps
            action_seconds = action_list[i]["speed"]
            action_frame = math.ceil(action_seconds * self.default_fps)
            current_frame += action_frame

            # Extract arm parameters
            arm_params = [
                action_list[i]["shoulder_spin"],
                action_list[i]["shoulder_upperarm"],
                action_list[i]["upperarm_forearm"],
                action_list[i]["forearm_hand"],
                action_list[i]["hand_finger"],
            ]

            # set arm animation
            self.control_arm_ankles(angles_list=arm_params, frame=current_frame)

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
        bpy.ops.render.render(animation=True)

    def control_arm_ankles(self, angles_list, frame):
        shoulder_angle, upperarm_angle, forearm_angle, hand_angle, finger_mode = (
            angles_list
        )

        # activate the arm object
        bpy.context.view_layer.objects.active = self.eHMI_obj

        # switch to pose mode
        bpy.ops.object.mode_set(mode="POSE")

        # set the frame
        bpy.context.scene.frame_set(frame)

        # Access shoulder bone and apply rotation
        shoulder_bone = self.eHMI_obj.pose.bones.get("shoulder_bone")
        if shoulder_bone:
            # Set rotation mode and apply rotation
            shoulder_bone.rotation_mode = "XYZ"
            shoulder_bone.rotation_euler = (0, math.radians(shoulder_angle), 0)
            shoulder_bone.keyframe_insert(data_path="rotation_euler")
        else:
            print("Bone 'shoulder_bone' not found.")
            raise ValueError("Bone not found.")

        # Access upperarm bone and apply rotation
        upperarm_bone = self.eHMI_obj.pose.bones.get("upperarm_bone")
        if upperarm_bone:
            # Set rotation mode and apply rotation
            upperarm_bone.rotation_mode = "XYZ"
            upperarm_bone.rotation_euler = (math.radians(upperarm_angle), 0, 0)
            upperarm_bone.keyframe_insert(data_path="rotation_euler")
        else:
            print("Bone 'upperarm_bone' not found.")
            raise ValueError("Bone not found.")

        # Access forearm bone and apply rotation
        forearm_bone = self.eHMI_obj.pose.bones.get("forearm_bone")
        if forearm_bone:
            # Set rotation mode and apply rotation
            forearm_bone.rotation_mode = "XYZ"
            forearm_bone.rotation_euler = (math.radians(forearm_angle), 0, 0)
            forearm_bone.keyframe_insert(data_path="rotation_euler")
        else:
            print("Bone 'forearm_bone' not found.")
            raise ValueError("Bone not found.")

        # Access hand bone and apply rotation
        hand_bone = self.eHMI_obj.pose.bones.get("hand_bone")
        if hand_bone:
            # Set rotation mode and apply rotation
            hand_bone.rotation_mode = "XYZ"
            hand_bone.rotation_euler = (math.radians(hand_angle), 0, 0)
            hand_bone.keyframe_insert(data_path="rotation_euler")
        else:
            print("Bone 'hand_bone' not found.")
            raise ValueError("Bone not found.")

        # Access finger bones and apply rotation
        finger_bone_1 = self.eHMI_obj.pose.bones.get("finger_bone_1")
        finger_bone_2 = self.eHMI_obj.pose.bones.get("finger_bone_2")
        if finger_mode == "close":
            finger_angle = -70
        else:
            finger_angle = 0
        if finger_bone_1 and finger_bone_2:
            # Set rotation mode and apply rotation
            finger_bone_1.rotation_mode = "XYZ"
            finger_bone_1.rotation_euler = (math.radians(finger_angle), 0, 0)
            finger_bone_1.keyframe_insert(data_path="rotation_euler")
            finger_bone_2.rotation_mode = "XYZ"
            finger_bone_2.rotation_euler = (math.radians(finger_angle), 0, 0)
            finger_bone_2.keyframe_insert(data_path="rotation_euler")
        else:
            print("Bone 'finger_bone' not found.")
            raise ValueError("Bone not found.")

        # Update the scene
        #    bpy.context.view_layer.update()

        # switch back to object mode
        bpy.ops.object.mode_set(mode="OBJECT")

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
    arm_motion = ArmMotion(
        "blender/scene_arm_av.blend",
        model_name="Car_with_Arm",
    )

    action_list = [
        {
            "shoulder_spin": 45,
            "shoulder_upperarm": 20,
            "upperarm_forearm": 100,
            "forearm_hand": 15,
            "hand_finger": "open",
            "speed": 0.7,
        },
        {
            "shoulder_spin": 45,
            "shoulder_upperarm": 25,
            "upperarm_forearm": 90,
            "forearm_hand": 20,
            "hand_finger": "open",
            "speed": 0.5,
        },
        {
            "shoulder_spin": 45,
            "shoulder_upperarm": 20,
            "upperarm_forearm": 100,
            "forearm_hand": 15,
            "hand_finger": "open",
            "speed": 0.5,
        },
        {
            "shoulder_spin": 45,
            "shoulder_upperarm": 25,
            "upperarm_forearm": 90,
            "forearm_hand": 20,
            "hand_finger": "open",
            "speed": 0.5,
        },
        {
            "shoulder_spin": 0,
            "shoulder_upperarm": 0,
            "upperarm_forearm": 120,
            "forearm_hand": 0,
            "hand_finger": "close",
            "speed": 1.3,
        },
    ]

    direction = "1 o'clock"  # could be 1, 2, ..., 12 o'clock, mappintg to 1, 2, ..., 12
    safety_level = "critical_safety"  # could be "critical_safety", "moderate_safety", "routine_safety", mapping to ""Close", "Medium", "Far"

    arm_motion.generate_animation(
        action_list=action_list,
        saving_path="out/test.mp4",
        direction=direction,
        safety_level=safety_level,
        start_frame=0,
    )
