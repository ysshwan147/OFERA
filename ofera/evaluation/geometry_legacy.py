"""Tracker geometry extraction used by ofera.evaluation.geometry."""
import numpy as np
from tracker import Tracker
import torch
from pytorch3d.renderer import PerspectiveCameras
from pytorch3d.transforms import rotation_6d_to_matrix

@torch.no_grad()
def extract_and_save(config, checkpoint_path, output_path):

    tracker = Tracker(config, device='cuda:0')


    data = np.load(checkpoint_path, allow_pickle=True)

    exp   = torch.from_numpy(data['exp']).unsqueeze(1).to(tracker.device)
    shape = torch.from_numpy(data['shape']).unsqueeze(1).to(tracker.device)
    eyes  = torch.from_numpy(data['eyes']).unsqueeze(1).to(tracker.device)
    jaw   = torch.from_numpy(data['jaw']).unsqueeze(1).to(tracker.device)
    R     = torch.from_numpy(data['R']).unsqueeze(1).to(tracker.device)
    t     = torch.from_numpy(data['t']).unsqueeze(1).to(tracker.device)
    pp    = torch.from_numpy(data['pp']).unsqueeze(1).to(tracker.device)
    fl    = torch.from_numpy(data['fl']).unsqueeze(1).to(tracker.device)
    image_size = tracker.image_size


    result_data = {key: [] for key in ['vertices', 'faces', 'lmk68', 'lmkMP']}



    for i in range(len(exp)):
        tracker.cameras = PerspectiveCameras(
                device=tracker.device,
                principal_point=pp[i],
                focal_length=fl[i],
                R=rotation_6d_to_matrix(R[i]), T=t[i],
                image_size=image_size
            )
        verts, lmk68, lmkMP = tracker.flame(
            cameras=torch.inverse(tracker.cameras.R),
            shape_params=shape[i],
            expression_params=exp[i],
            eye_pose_params=eyes[i],
            jaw_pose_params=jaw[i]
        )


        v     = verts[0].cpu().numpy()         # (N, 3)
        f     = tracker.diff_renderer.faces[0].cpu().numpy()  # (M, 3)
        lm68  = lmk68[0].cpu().numpy()
        lmMP  = lmkMP[0].cpu().numpy()

        result_data['vertices'].append(v)
        result_data['faces'].append(f)
        result_data['lmk68'].append(lm68)
        result_data['lmkMP'].append(lmMP)

    for key in result_data:
        result_data[key] = np.stack(result_data[key], axis=0)


    np.savez(output_path, **result_data)
    print(f"[Saved] {output_path}")
