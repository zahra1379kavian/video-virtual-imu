"""Extract video frames and describe motion with Qwen3-VL-8B-Instruct.

Environment: envs/kimodo (transformers 5.1.0, which includes Qwen3-VL). The model runs on one card
in float16 from the pinned local snapshot; nothing is sent over the network.

A1 (paper Table 17): 32 frames sampled uniformly over the piece, 512 x 512.
A2 (paper A.2): one prompt (template + JSON schema, copied verbatim), queried 5 times per piece.
    The paper does not state the sampling temperature; 0.7 is our setting (PLAN.md deviation table).
"""
from study_paths import STUDY_STORE

import os
from pathlib import Path

import numpy as np

STORAGE = STUDY_STORE
MODEL = STORAGE / 'hf_home/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
FRAMES, SIDE = 32, 512
QUERIES, TEMPERATURE, MAX_NEW_TOKENS = 5, 0.7, 1400


def sample_frames(video, first, last, count=FRAMES, side=SIDE):
    """Uniform temporal sampling of `count` frames from frames first..last (inclusive) of a 30 Hz clip video.

    If the piece has fewer frames than `count`, frames repeat (nearest-neighbour padding, paper A.1).
    Returns uint8 array (count, side, side, 3) and the chosen frame indices.
    """
    import av
    wanted = np.rint(np.linspace(first, last, count)).astype(int)
    needed, images = set(wanted.tolist()), {}
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        for index, frame in enumerate(container.decode(stream)):
            if index > last:
                break
            if index in needed:
                images[index] = frame.reformat(side, side, format='rgb24', interpolation='AREA').to_ndarray()
    missing = needed - set(images)
    if missing:
        raise ValueError(f'{video}: frames {sorted(missing)[:5]} could not be decoded')
    return np.stack([images[i] for i in wanted]), wanted


class QwenVL:
    """Qwen3-VL-8B-Instruct in float16.

    The 32-frame prompt has about 5,000 tokens. On the TITAN RTX (no FlashAttention) reading it needs
    about 6 GiB on top of the 16 GiB of weights, which does not fit on one 24 GB card, so by default the
    weights are spread over both cards (`devices='auto'`).
    """

    def __init__(self, devices='auto', dtype='float16', per_card_gib=11):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        if devices == 'auto' and torch.cuda.device_count() > 1:
            placement = dict(device_map='auto', max_memory={i: f'{per_card_gib}GiB' for i in range(torch.cuda.device_count())})
        elif devices == 'cpu':
            placement = dict(device_map={'': 'cpu'})
        else:
            placement = dict(device_map={'': 'cuda:0' if devices == 'auto' else devices})
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, local_files_only=True, torch_dtype=getattr(torch, dtype), attn_implementation='sdpa', **placement).eval()
        self.dtype = dtype

    def inputs(self, frames, prompt, frame_rate):
        """One user turn: the sampled frames as a video, with their true time stamps, followed by the prompt."""
        from PIL import Image
        video = [Image.fromarray(frame) for frame in frames]
        messages = [dict(role='user', content=[dict(type='video', video=video), dict(type='text', text=prompt)])]
        metadata = [dict(total_num_frames=len(video), fps=float(frame_rate), frames_indices=list(range(len(video))))]
        batch = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                                   return_tensors='pt', do_sample_frames=False, video_metadata=metadata)
        batch.pop('token_type_ids', None)
        return batch.to(self.model.device)

    def ask_plain(self, frames, prompt, frame_rate, max_new_tokens=MAX_NEW_TOKENS):
        """One greedy answer through the library's standard `generate` (used to verify `ask`)."""
        batch = self.inputs(frames, prompt, frame_rate)
        with self.torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, batch['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()

    def ask(self, frames, prompt, frame_rate, queries=QUERIES, temperature=TEMPERATURE, seed=0, max_new_tokens=MAX_NEW_TOKENS):
        """Return `queries` independent answers to the same prompt (temperature 0: one greedy answer).

        The prompt is read once; its key-value cache is then copied `queries` times and the answers are
        sampled side by side. This gives the same distribution as `queries` separate calls, and reading
        the prompt once is what makes five answers fit in memory.
        """
        torch = self.torch
        batch = self.inputs(frames, prompt, frame_rate)
        prompt_tokens = batch['input_ids'].shape[1]
        n = 1 if temperature <= 0 else queries
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            prefix = dict(batch)
            prefix['input_ids'], prefix['attention_mask'] = batch['input_ids'][:, :-1], batch['attention_mask'][:, :-1]
            read = self.model(**prefix, use_cache=True).past_key_values
            # Copy the prompt's cache into a pre-allocated cache for n answers (no re-allocation per new token).
            from transformers import StaticCache
            total = prompt_tokens + max_new_tokens
            cache = StaticCache(config=self.model.config, max_cache_len=total)
            for target, source in zip(cache.layers, read.layers):
                keys, values = source.keys, source.values                    # (1, heads, prompt_tokens - 1, dim)
                target.dtype, target.device = keys.dtype, keys.device
                target.max_batch_size, target.num_heads = n, keys.shape[1]
                target.k_head_dim, target.v_head_dim = keys.shape[-1], values.shape[-1]
                target.keys = torch.zeros((n, keys.shape[1], total, keys.shape[-1]), dtype=keys.dtype, device=keys.device)
                target.values = torch.zeros((n, values.shape[1], total, values.shape[-1]), dtype=values.dtype, device=values.device)
                target.keys[:, :, :keys.shape[2]] = keys
                target.values[:, :, :values.shape[2]] = values
                target.is_initialized = True
                source.keys = source.values = None
            del read
            sampling = dict(do_sample=False) if temperature <= 0 else dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
            out = self.model.generate(input_ids=batch['input_ids'].repeat(n, 1), attention_mask=batch['attention_mask'].repeat(n, 1),
                                      past_key_values=cache, max_new_tokens=max_new_tokens, **sampling)
        texts = self.processor.batch_decode(out[:, prompt_tokens:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return [text.strip() for text in texts], int(prompt_tokens)
