"""Rasterize an articulated SMPL-X template with an ankle pivot and fixed feet."""

from paths import SMPL
from conditions import CASES, TIMES, FPS, W, H, DIST, F
import json
import av
import torch
import smplx
import numpy as np
from pytorch3d.structures import Meshes
from pytorch3d.renderer.mesh.rasterize_meshes import rasterize_meshes


def model():
    m = smplx.SMPLX(str(SMPL), use_pca=False, flat_hand_mean=True)
    pose = torch.zeros(1, 63)
    pose[0, 47], pose[0, 50] = -1.32, 1.32
    out = m(body_pose=pose)
    j = out.joints[0]
    v = out.vertices[0].cuda()
    # Mesh X projects to image left, Y up, Z toward the camera. Spine1 has an 8 cm posterior mount offset.
    pivot = torch.tensor([j[3, 0], j[7:9, 1].mean(), 0.0], device="cuda")
    h = float(j[3, 1] - pivot[1].cpu())
    info = dict(
        lever=h,
        height=float(v[:, 1].max() - v[:, 1].min()),
        center_y=float((v[:, 1].max() + v[:, 1].min()) / 2),
        lumbar_z=float(j[3, 2] - 0.08),
    )
    return v - pivot, pivot, m.faces_tensor.cuda(), info


def surface(pts, normals):
    x, y, z = pts.T
    rgb = pts.new_tensor([207, 151, 113]).expand(len(x), 3).clone()

    def paint(mask, color):
        rgb[mask] = rgb.new_tensor(color)

    paint(
        (y > 0.335 + 0.025 * torch.cos(20 * x)) | ((y > 0.228) & (z < -0.016)),
        [53, 39, 32],
    )
    paint((y < -0.325) & (x.abs() < 0.186), [42, 55, 81])
    paint((y < -0.325) & (y > -0.36) & (x.abs() < 0.176), [89, 106, 128])
    paint(y < -1.21, [219, 221, 216])
    shirt = (
        (y > -0.325)
        & (y < 0.107)
        & ((x.abs() < 0.153) | (y > -0.102))
        & ((x.abs() > 0.074) | (y < 0.043))
    )
    paint(shirt, [36, 116, 123])
    paint(shirt & ((y + 0.3).remainder(0.066) < 0.011), [148, 199, 182])
    paint(shirt & ((x + 0.21).remainder(0.088) < 0.008), [22, 79, 90])
    paint((y < -0.325) & (y > -0.41) & (x.abs() > 0.2), [201, 139, 107])
    paint(
        (y > 0.238) & (y < 0.253) & ((x - 0.009).abs() < 0.019) & (z > 0.082),
        [143, 74, 60],
    )
    paint(
        ((y - 0.292) ** 2 + ((x - 0.01).abs() - 0.032) ** 2 < 0.006**2) & (z > 0.06),
        [48, 40, 36],
    )
    light = 0.55 + 0.52 * (normals @ pts.new_tensor([0.37, 0.44, 0.81])).clamp(min=0)
    return rgb * light[:, None]


def render(v, pivot, faces, info, bg, x):
    # sin(angle) = -x/h. Blend the shins near the ankles into planted feet.
    alpha = -np.arcsin(x / info["lever"]) * torch.clamp(v[:, 1] / 0.18, 0, 1)
    c, s = alpha.cos(), alpha.sin()
    pts = (
        torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], 1)
        + pivot
    )
    normals = Meshes(verts=[pts], faces=[faces]).verts_normals_packed()
    d = DIST - pts[:, 2]
    ndc = torch.stack(
        [pts[:, 0] * F / d * 2 / H, (pts[:, 1] - info["center_y"]) * F / d * 2 / H, d],
        1,
    )
    # 2x supersampling and perspective-correct interpolation of material coordinates.
    ids, _, bary, _ = rasterize_meshes(
        Meshes(verts=[ndc], faces=[faces]),
        image_size=(2 * H, 2 * W),
        faces_per_pixel=1,
        perspective_correct=True,
        max_faces_per_bin=22000,
    )
    ids = ids[0, :, :, 0]
    keep = ids >= 0
    vertices = faces[ids[keep]]
    weights = bary[0, :, :, 0][keep][:, :, None]
    tex = (weights * v[vertices]).sum(1) + pivot
    ns = (weights * normals[vertices]).sum(1)
    img = bg.clone()
    img[keep] = surface(tex, ns)
    return img.reshape(H, 2, W, 2, 3).mean((1, 3)).clamp(0, 255).byte().cpu().numpy()


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    v, pivot, faces, info = model()
    print(info, flush=True)
    rng = torch.Generator(device="cuda").manual_seed(184)
    y, x = torch.meshgrid(
        torch.arange(2 * H, device="cuda"),
        torch.arange(2 * W, device="cuda"),
        indexing="ij",
    )
    wall = torch.tensor([217.0, 213.0, 204.0], device="cuda")
    bg = wall + 13 * torch.randn(
        (H // 3, W // 3, 1), device="cuda", generator=rng
    ).repeat_interleave(6, 0).repeat_interleave(6, 1)
    bg[y > 1.68 * H] *= 0.73
    bg[(y > 1.64 * H) & (y < 1.68 * H)] *= 0.5
    bg *= (
        1 - 0.3 * torch.exp(-(((x - W) / 210.0) ** 2) - ((y - 1.86 * H) / 22.0) ** 2)
    )[:, :, None]
    for folder, a, f in CASES:
        if (folder / "scene.json").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        frames = {}
        with av.open(str(folder / "input.mp4"), "w") as out:
            stream = out.add_stream("libx264", rate=FPS)
            stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
            stream.options = dict(crf="18", threads="2", preset="veryfast")
            for shift in np.round(0.001 * a * np.sin(2 * np.pi * f * TIMES), 10):
                if shift not in frames:
                    frames[shift] = render(v, pivot, faces, info, bg, shift)
                frame = av.VideoFrame.from_ndarray(frames[shift], format="rgb24")
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        (folder / "scene.json").write_text(
            json.dumps(dict(**info, mm=a, hz=f), indent=2)
        )
        print(folder.name, flush=True)


if __name__ == "__main__":
    main()
