"""A7: HY-Motion 1.0 as published, driven from our own script (environment: envs/vsmp).

Upstream code is used unchanged (commit 4e426f5). We only
  * point its two text encoders at the pinned local Hugging Face snapshots,
  * keep its LLM prompt rewrite and duration guess switched off (they are never loaded),
  * pass a fixed list of seeds and the exact number of frames.
Sampling settings are the ones in the released `config.yml`: 50 Euler steps, text guidance 5.0,
30 frames per second, at most 360 frames (12 s).

The text encoder (Qwen3-8B + CLIP-L) and the motion model are loaded one after the other, so
one 24 GB card is enough: prompts are encoded once and cached, then the text encoder is freed.
"""
from study_paths import STUDY_STORE

import hashlib
import os
from pathlib import Path
import sys

import numpy as np

STORAGE = STUDY_STORE
REPO = STORAGE / 'upstream/HY-Motion-1.0'
HUB = STORAGE / 'hf_home/hub'
REVISIONS = {'tencent/HY-Motion-1.0': '620dd559f8d964aac2f82f1204fe6a35ad8ad14d',
             'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
             'openai/clip-vit-large-patch14': '32bd64288804d66eefd0ccbe215aa642df71cc41'}
FPS = 30
MAX_FRAMES = 360
JOINTS = ['Pelvis', 'L_Hip', 'R_Hip', 'Spine1', 'L_Knee', 'R_Knee', 'Spine2', 'L_Ankle', 'R_Ankle', 'Spine3', 'L_Foot', 'R_Foot',
          'Neck', 'L_Collar', 'R_Collar', 'Head', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist']


def snapshot(repo):
    path = HUB / ('models--' + repo.replace('/', '--')) / 'snapshots' / REVISIONS[repo]
    if not path.is_dir():
        raise FileNotFoundError(f'Pinned snapshot is missing: {path}')
    return path


def enter_upstream():
    """Upstream uses paths relative to its repository root (stats/, the wooden body model)."""
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from hymotion.network.text_encoders import text_encoder
    text_encoder.LLM_ENCODER_LAYOUT['qwen3']['module_path'] = str(snapshot('Qwen/Qwen3-8B'))
    text_encoder.SENTENCE_EMB_LAYOUT['clipl']['module_path'] = str(snapshot('openai/clip-vit-large-patch14'))


def load_config(variant='HY-Motion-1.0'):
    import yaml
    folder = snapshot('tencent/HY-Motion-1.0') / variant
    return yaml.load((folder / 'config.yml').read_text(), Loader=yaml.FullLoader), folder / 'latest.ckpt'


def build_text_encoder(device, dtype=None, variant='HY-Motion-1.0'):
    """HYTextModel as upstream builds it (Qwen3-8B in bfloat16, CLIP-L in float32). `dtype` overrides the LLM dtype."""
    import torch
    enter_upstream()
    from hymotion.network.text_encoders.text_encoder import HYTextModel
    config, _ = load_config(variant)
    encoder = HYTextModel(**config['train_pipeline_args']['text_encoder_cfg'])
    if dtype is not None:
        encoder.llm_text_encoder = encoder.llm_text_encoder.to(getattr(torch, dtype))
    return encoder.to(device).eval()


def prompt_key(prompt):
    return hashlib.sha1(prompt.encode('utf-8')).hexdigest()[:16]


def encode_prompts(prompts, cache, device='cuda:0', dtype=None, batch=8):
    """Encode each distinct prompt once; results are cached as float32 npz files keyed by the prompt hash."""
    import torch
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    todo = [p for p in dict.fromkeys(prompts) if not (cache / f'{prompt_key(p)}.npz').is_file()]
    if not todo:
        return
    encoder = build_text_encoder(device, dtype)
    with torch.no_grad():
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            vtxt, ctxt, length = encoder.encode(chunk)
            for index, prompt in enumerate(chunk):
                np.savez(cache / f'{prompt_key(prompt)}.npz', prompt=prompt, text_vec_raw=vtxt[index].float().cpu().numpy(),
                         text_ctxt_raw=ctxt[index].float().cpu().numpy(), text_ctxt_raw_length=int(length[index]))
    del encoder
    torch.cuda.empty_cache()


def build_pipeline(device='cuda:0', variant='HY-Motion-1.0'):
    import torch
    enter_upstream()
    from hymotion.utils.loaders import load_object
    config, checkpoint = load_config(variant)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)       # upstream would silently continue with random weights
    pipeline = load_object(config['train_pipeline'], config['train_pipeline_args'], network_module=config['network_module'],
                           network_module_args=config['network_module_args'])
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model_state_dict']
    missing, unexpected = pipeline.load_state_dict(state, strict=False)
    core_missing = [k for k in missing if k.startswith('motion_transformer') or k.startswith('null_')]
    if core_missing:
        raise RuntimeError(f'Checkpoint lacks motion-model weights: {core_missing[:5]}')
    pipeline.motion_transformer.eval()
    pipeline.to(device)
    settings = dict(variant=variant, validation_steps=pipeline.validation_steps, text_guidance_scale=pipeline.text_guidance_scale,
                    train_frames=pipeline.train_frames, fps=pipeline.output_mesh_fps, random_generator_on_gpu=pipeline.random_generator_on_gpu)
    return pipeline, settings


def generate(pipeline, prompt, seeds, frames, cache):
    """One prompt, several seeds, exact length. Returns arrays for all seeds (S = number of seeds)."""
    import torch
    from hymotion.utils.geometry import rot6d_to_rotation_matrix
    if not 20 <= frames <= pipeline.train_frames:
        raise ValueError(f'HY-Motion length must be 20..{pipeline.train_frames} frames, got {frames}')
    device = next(pipeline.motion_transformer.parameters()).device
    saved = np.load(Path(cache) / f'{prompt_key(prompt)}.npz')
    n = len(seeds)
    hidden = dict(text_vec_raw=torch.from_numpy(saved['text_vec_raw'])[None].repeat(n, 1, 1).to(device),
                  text_ctxt_raw=torch.from_numpy(saved['text_ctxt_raw'])[None].repeat(n, 1, 1).to(device),
                  text_ctxt_raw_length=torch.tensor([int(saved['text_ctxt_raw_length'])] * n, device=device))
    with torch.no_grad():
        out = pipeline.generate(prompt, seed_input=list(seeds), duration_slider=frames / FPS, cfg_scale=None,
                                hidden_state_dict=hidden, length=frames)
    rot6d = out['rot6d'][:, :, :22].float()                       # (S, L, 22, 6), joint 0 = global root orientation
    rotations = rot6d_to_rotation_matrix(rot6d).numpy()            # (S, L, 22, 3, 3) local rotations
    transl = out['transl'].float().numpy()                         # (S, L, 3) metres, Y up, floor at y = 0
    body = pipeline.body_model
    rest = body.j_template[:22].cpu().numpy().astype(float)        # (22, 3) rest joint positions
    parents = body.parents[:22].cpu().numpy().astype(int)
    if not (np.isfinite(rotations).all() and np.isfinite(transl).all()):
        raise ValueError('HY-Motion returned nonfinite motion')
    return dict(local_rotations=rotations, translation=transl, rest=rest, parents=parents, fps=FPS, seeds=np.array(seeds))


def forward_kinematics(local_rotations, translation, rest, parents):
    """World joint positions (L, 22, 3) and world joint orientations (L, 22, 3, 3), the same chain upstream uses."""
    frames = local_rotations.shape[0]
    world_r = np.zeros((frames, 22, 3, 3))
    world_p = np.zeros((frames, 22, 3))
    for joint in range(22):
        parent = parents[joint]
        if parent < 0:
            world_r[:, joint] = local_rotations[:, joint]
            world_p[:, joint] = rest[joint] + translation
        else:
            world_r[:, joint] = world_r[:, parent] @ local_rotations[:, joint]
            world_p[:, joint] = world_p[:, parent] + np.einsum('tij,j->ti', world_r[:, parent], rest[joint] - rest[parent])
    return world_p, world_r
