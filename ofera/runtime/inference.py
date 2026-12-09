import numpy as np
import torch
import os
import sys

# for mlp
from pytorch3d.transforms import rotation_6d_to_matrix, matrix_to_axis_angle
from ofera.epm.mapper import ExpressionMapper
from ofera.bda import BlendshapeAlignment

from ofera.linear import DEFAULT_LINEAR_WEIGHTS, LinearMapper

# for fateavatar
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FATE_ROOT = os.path.join(ROOT, "FateAvatar")
if FATE_ROOT not in sys.path:
    sys.path.insert(0, FATE_ROOT)

from train.loader        import Loader
from train.callbacks     import ModelCallbacks

from common  import      load_config
from common  import      load_identity_info
from common  import      construct_model


def restore_working_directory(method):
    """Contain upstream relative-path requirements even when initialization fails."""
    from functools import wraps
    @wraps(method)
    def wrapped(*args, **kwargs):
        previous = os.getcwd()
        try:
            return method(*args, **kwargs)
        finally:
            os.chdir(previous)
    return wrapped


class Infer:
    @restore_working_directory
    def __init__(self, weights_path="weights", subject_name="", infer_type="mlp",
                 blendshape_alignment=False, *, avatar_workspace, avatar_config=None,
                 linear_weights=DEFAULT_LINEAR_WEIGHTS):

        self.infer_type = infer_type
        if infer_type not in ('mlp', 'mat', 'mp2flame'):
            raise ValueError(f'Unknown inference method: {infer_type}')
        avatar_workspace = os.path.join(ROOT, avatar_workspace)
        avatar_config = os.path.join(ROOT, avatar_config) if avatar_config else None
        self.blendshape_alignment = blendshape_alignment
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        weights_path = os.path.join(ROOT, weights_path)
        bs_names_path = os.path.join(ROOT, "weights", "bs_param_names.npy")
        self.bs_names = np.load(bs_names_path)

        assert len(self.bs_names) == 51, f"Expected 51 ARKit blendshapes, got {len(self.bs_names)}"

        self.flame_out_dim = 50     # expr param dimension

        print("Loading model...")
        # for mat
        if infer_type == "mat":
            bs_mat_path = os.path.join(ROOT, "weights", "mat_final.npy")
            self.bs_mat = np.load(bs_mat_path)

        # for mp2flame
        elif infer_type == "mp2flame":
            self.linear_mapper = LinearMapper(os.path.join(ROOT, linear_weights))

        # for mlp
        elif infer_type == "mlp":
            self.epm = ExpressionMapper(weights_path, self.device)
            self.model = self.epm.model


        self.mapping_dict = {
            'browDownLeft': 'bls_head.browDownLeft',
            'browDownRight': 'bls_head.browDownRight',
            'browInnerUp': 'bls_head.browInnerUp',
            'browOuterUpLeft': 'bls_head.browOuterUpLeft',
            'browOuterUpRight': 'bls_head.browOuterUpRight',
            'cheekPuff': 'bls_head.cheekPuff',
            'cheekSquintLeft': 'bls_head.cheekSquintLeft',
            'cheekSquintRight': 'bls_head.cheekSquintRight',
            'eyeBlinkLeft': 'bls_head.eyeBlinkLeft',
            'eyeBlinkRight': 'bls_head.eyeBlinkRight',
            'eyeLookDownLeft': 'bls_head.eyeLookDownLeft',
            'eyeLookDownRight': 'bls_head.eyeLookDownRight',
            'eyeLookInLeft': 'bls_head.eyeLookInLeft',
            'eyeLookInRight': 'bls_head.eyeLookInRight',
            'eyeLookOutLeft': 'bls_head.eyeLookOutLeft',
            'eyeLookOutRight': 'bls_head.eyeLookOutRight',
            'eyeLookUpLeft': 'bls_head.eyeLookUpLeft',
            'eyeLookUpRight': 'bls_head.eyeLookUpRight',
            'eyeSquintLeft': 'bls_head.eyeSquintLeft',
            'eyeSquintRight': 'bls_head.eyeSquintRight',
            'eyeWideLeft': 'bls_head.eyeWideLeft',
            'eyeWideRight': 'bls_head.eyeWideRight',
            'jawForward': 'bls_head.jawForward',
            'jawLeft': 'bls_head.jawLeft',
            'jawOpen': 'bls_head.jawOpen',
            'jawRight': 'bls_head.jawRight',
            'mouthClose': 'bls_head.mouthClose',
            'mouthDimpleLeft': 'bls_head.mouthDimpleLeft',
            'mouthDimpleRight': 'bls_head.mouthDimpleRight',
            'mouthFrownLeft': 'bls_head.mouthFrownLeft',
            'mouthFrownRight': 'bls_head.mouthFrownRight',
            'mouthFunnel': 'bls_head.mouthFunnel',
            'mouthLeft': 'bls_head.mouthLeft',
            'mouthLowerDownLeft': 'bls_head.mouthLowerDownLeft',
            'mouthLowerDownRight': 'bls_head.mouthLowerDownRight',
            'mouthPressLeft': 'bls_head.mouthPressLeft',
            'mouthPressRight': 'bls_head.mouthPressRight',
            'mouthPucker': 'bls_head.mouthPucker',
            'mouthRight': 'bls_head.mouthRight',
            'mouthRollLower': 'bls_head.mouthRollLower',
            'mouthRollUpper': 'bls_head.mouthRollUpper',
            'mouthShrugLower': 'bls_head.mouthShrugLower',
            'mouthShrugUpper': 'bls_head.mouthShrugUpper',
            'mouthSmileLeft': 'bls_head.mouthSmileLeft',
            'mouthSmileRight': 'bls_head.mouthSmileRight',
            'mouthStretchLeft': 'bls_head.mouthStretchLeft',
            'mouthStretchRight': 'bls_head.mouthStretchRight',
            'mouthUpperUpLeft': 'bls_head.mouthUpperUpLeft',
            'mouthUpperUpRight': 'bls_head.mouthUpperUpRight',
            'noseSneerLeft': 'bls_head.noseSneerLeft',
            'noseSneerRight': 'bls_head.noseSneerRight'
        }

        # init
        self.cwd = os.getcwd()
        os.chdir(FATE_ROOT)

        self.config = os.path.abspath(avatar_config) if avatar_config else os.path.join(FATE_ROOT, "config", "fateavatar.yaml")
        self.model_name = "FateAvatar"
        self.name = f"fateavatar_insta_{subject_name}"
        self.workspace = os.path.abspath(avatar_workspace)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.seed = 42
        self.bg_color = 'white'
        self.ckpt_path = f"{self.workspace}/checkpoints_fullhead/fullhead.pth"

        # ----------------------------  override config ---------------------------- #
        self.cfg = load_config(
            self.config,
            overrides={
                "name":         self.name,
                "workspace":    self.workspace,
                "bg_color":     self.bg_color
                }
            )

        # ---------------------------- load identity info ---------------------------- #
        identity_dict = load_identity_info(self, self.cfg)

        # ---------------------------------- model ----------------------------------- #
        avatar = construct_model(
            self,
            self.cfg.model,
            0.0,
            identity_dict = identity_dict
        )

        # -------------------------- loading trained avatar -------------------------- #
        loader = Loader(
            self.name,
            self.cfg,
            avatar,
            self.device,
            workspace       = self.workspace,
            use_checkpoint  = self.ckpt_path
        )

        # overwrite
        self.avatar = loader.model

        self.flame_exp_param = torch.zeros(self.cfg.model.n_exp).to(self.device)
        self.flame_pose_param = torch.zeros(15).to(self.device)

        # self.xyz, self.rotation, self.scale, self.opacity, self.features_dc, self.features_rest = self.avatar.init_update_gs()
        self.xyz, self.rotation, self.scale, self.opacity, self.features_dc, self.features_rest = self.avatar.update_gs(
            self.flame_exp_param.unsqueeze(0),
            self.flame_pose_param.unsqueeze(0)
        )

        self.rotation = torch.nn.functional.normalize(self.rotation)
        self.scale = torch.exp(self.scale)
        self.opacity = torch.sigmoid(self.opacity)

        self.features_rest = torch.zeros((self.xyz.shape[0], 45), dtype=torch.float32).to(self.device)

        os.chdir(self.cwd)

        self.SMOOTHING_FACTOR = 1
        self.prev_blend_scores = np.zeros([51], dtype=np.float32)

        if self.blendshape_alignment:
            self.meta2mp_model = BlendshapeAlignment(os.path.join(ROOT, "weights", "linear_meta_to_mediapipe.pkl"))


    @restore_working_directory
    @torch.no_grad()
    def infer(self, arkit_stream: dict) -> bytes:

        arkit_input_raw = np.array([arkit_stream[self.mapping_dict[bs]] for bs in self.bs_names], dtype=np.float32)
        if not np.isfinite(arkit_input_raw).all():
            raise ValueError("Blendshape input contains non-finite values")
        arkit_input = arkit_input_raw / 100.0

        arkit_input = self.SMOOTHING_FACTOR * arkit_input + (1-self.SMOOTHING_FACTOR) * self.prev_blend_scores
        arkit_input = np.clip(arkit_input, 0.0, 1.0)
        self.prev_blend_scores = arkit_input

        if self.blendshape_alignment:
            arkit_input = self.meta2mp_model.predict(arkit_input.reshape(1, -1)).flatten()

        flame_out_dim = self.flame_out_dim

        if self.infer_type == "mat":
            result = np.dot(arkit_input, self.bs_mat)

            expr = result[:100].astype(np.float32)
            jaw_pose = result[100:103].astype(np.float32)
            eyes_pose = np.zeros(6, dtype=np.float32)

        elif self.infer_type == "mp2flame":
            expr, jaw_pose, eyes_pose = self.linear_mapper.predict(arkit_input.reshape(1, -1))
            expr = expr[0, :100].astype(np.float32)
            jaw_pose = jaw_pose[0, :3].astype(np.float32)
            eyes_pose = eyes_pose[0, :6].astype(np.float32)

        elif self.infer_type == "mlp":
            parameters = self.epm.predict(arkit_input.reshape(1, -1))[0]
            expr = np.zeros((self.cfg.model.n_exp,), dtype=np.float32)
            expr[:flame_out_dim] = parameters[:flame_out_dim]
            jaw_pose_6d = parameters[flame_out_dim:flame_out_dim + 6]
            eyes_pose_6d = parameters[flame_out_dim + 6:]
            eyeL_6d = eyes_pose_6d[:6]
            eyeR_6d = eyes_pose_6d[6:]


            jaw_pose_6d_t = torch.tensor(jaw_pose_6d, dtype=torch.float32, device=self.device).unsqueeze(0)   # (1, 6)
            eyes_6d_t = torch.tensor(np.stack([eyeL_6d, eyeR_6d], axis=0), dtype=torch.float32, device=self.device)  # (2, 6)

            jaw_rotmat = rotation_6d_to_matrix(jaw_pose_6d_t)   # (1, 3, 3)
            eyes_rotmat = rotation_6d_to_matrix(eyes_6d_t)      # (2, 3, 3)

            jaw_pose = matrix_to_axis_angle(jaw_rotmat).squeeze(0).detach().cpu().numpy()   # (3,)
            eyes_pose = matrix_to_axis_angle(eyes_rotmat).detach().cpu().numpy().reshape(-1)  # (6,)


        # FateAvatar
        self.cwd = os.getcwd()
        os.chdir(FATE_ROOT)

        self.flame_exp_param = torch.from_numpy(expr).to(self.device)
        self.flame_pose_param[6:9] = torch.from_numpy(jaw_pose).to(self.device)
        self.flame_pose_param[9:15] = torch.from_numpy(eyes_pose).to(self.device)


        self.xyz, self.rotation, self.scale, _, _, _ = self.avatar.update_gs(
            self.flame_exp_param.unsqueeze(0),
            self.flame_pose_param.unsqueeze(0)
        )

        self.rotation = torch.nn.functional.normalize(self.rotation)
        self.scale = torch.exp(self.scale)

        xyz = self.xyz.detach().cpu().numpy()
        rotation = self.rotation.detach().cpu().numpy()
        scale = self.scale.detach().cpu().numpy()

        os.chdir(self.cwd)

        jaw_pose *= 180.0 / np.pi
        eyes_pose *= 180.0 / np.pi

        expr_byte = expr[:flame_out_dim].astype(np.float32).tobytes()
        jaw_pose_byte = jaw_pose.astype(np.float32).tobytes()
        eyes_pose_byte = eyes_pose.astype(np.float32).tobytes()

        combined = np.concatenate([
            xyz, rotation, scale
        ], axis=1).astype(np.float32).tobytes()

        payload = expr_byte + jaw_pose_byte + eyes_pose_byte + combined

        return payload

