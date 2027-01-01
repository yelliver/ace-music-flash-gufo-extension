#!/usr/bin/env python3
"""Record what each stage of the official ACE Music V1 Flash code reads and writes.

The port replays these inputs and compares its outputs, so no test depends on
matching a random generator. Everything runs in float32 on the CPU unless
--sample asks for a whole song on another device.

    python reference/run_official.py --code <ACE-Music-V1-Flash checkout> \
        --model <weights directory> --out oracle --stages protocol lm dit decoder
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

CAPTION = "Warm Vietnamese pop ballad, soft female voice, piano and strings, 76 BPM"
LYRICS = """[Verse]
Chiều rơi trên mái phố xưa
Gió đưa hương lúa qua mùa
Mẹ ngồi vá lại áo cũ
Kể chuyện trăng sáng ngày thơ

[Chorus]
Về đây nghe tiếng ru hời
Nhẹ như mây trắng giữa trời
Dẫu mai ngàn nẻo xa xôi
Lòng con vẫn mãi quê tôi"""


def options(**changes):
    from acemusic.options import validate_options

    return validate_options({"caption": CAPTION, "lyrics": LYRICS, "seed": 7, **changes})


def chat_text(contract, abc):
    user = contract.prepare_user_prompt(CAPTION, LYRICS)
    return contract.build_chat_prompt(user + f"\n\n# Reference\nnone\nuse_abc: {str(abc).lower()}")


def record_protocol(args):
    """Prompt texts and ids, conditions, sampling math and noise."""
    from transformers import AutoTokenizer

    from acemusic import options as opts
    from acemusic.backend.pytorch.dit_noise import seeded_noise
    from acemusic.backend.pytorch.lm_transformers import penalize, truncate
    from acemusic.lm import conditions, contract, stages

    lm = AutoTokenizer.from_pretrained(args.model / "lm", extra_special_tokens={})
    dit = AutoTokenizer.from_pretrained(args.model / "dit/tokenizer")
    texts = [
        chat_text(contract, True),
        chat_text(contract, False),
        "<think>\nbpm: 76\ncaption: A warm\n  ballad: \"soft\"\nduration: 120\n</think>\n<abc>\nX:1\n",
        "</abc>\n\n<|00000|><|32767|><|im_end|>",
        "naïve café \u1ea1\u0323 日本語 한국어 12345  \n\n\t x",
        "I'll say it's DON'T we'Re  \r\n \n  x\u00a0y\u3000",
        "<|0000|> <|im_end <<think> <|00012|><",
        "[V: Vocal] ^F,2 (3abc z4 | \"Gm7\" d'>e' |]\n",
        '\u0939\u093f\u0928\u094d\u0926\u0940 \u0e44\u0e17\u0e22 \u05e2\u05d1\u05e8\u05d9\u05ea e\u0323\u0302 \u0301 \U0001f3b5\U0001f3b6!!\n\n\ufb01 \u2167 \u0663',
    ]
    prompts = [
        {"caption": c, "lyrics": l, "user": contract.prepare_user_prompt(c, l),
         "instrumental": contract.is_instrumental_lyric(l)}
        for c, l in [(CAPTION, LYRICS), ("  Lo-fi  ", ""), ("Rock", "[Verse]\r\n  Hello \r\n[Chorus] la"),
                     ("Jazz", "[Intro]\n[ * ]\n\u200b\n[00:12] [Solo]"), ("Long", "\u00e2m " * 1500)]
    ]
    plans = []
    for text in [
        "<think>\nbpm: 76\ncaption: A warm ballad with piano\nduration: 120\nkeyscale: G major\nlanguage: vi\ntimesignature: 4\n</think>",
        "<think>\nbpm: 128\ncaption: \"Quoted: yes\"\nduration: 95\nkeyscale: B♭ minor\nlanguage: 'no'\ntimesignature: '3'\n</think>",
        "<think>\nbpm: 90.5\ncaption: 'It''s a long description that\n  wraps over lines'\nduration: 200\nkeyscale: N/A\nlanguage: en\ntimesignature: 6\n</think>",
        "<think>\ncaption: Plain words that go on\n  and wrap\n  twice\nduration: 60\nlanguage: unknown\n</think>",
        "<think>\ncaption: \"Line one \\\n  \\ joined \\u00e9\"\nduration: 61\n</think>",
    ]:
        meta = contract.parse_cot_metadata(text)
        plans.append({
            "text": text,
            "metadata": {k: str(v) for k, v in meta.items()},
            "duration_45": contract.replace_cot_duration(text, 45, units_per_second=1),
            "given": stages.given_plan_prefix(text, {"bpm": "100", "duration": "45", "language": "vi"}),
        })
    condition = conditions.Condition(caption="A warm ballad", lyrics=LYRICS, duration_seconds=44.2, bpm=76,
                                     timesignature="4", keyscale="G major", vocal_language="vi")
    bare = conditions.Condition(caption="Beat", lyrics="[Instrumental]", duration_seconds=30)
    scores = [
        "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=76\nV: Vocal clef=treble\nK:Gm\n[V: Vocal] G4 A4 | B4 c",
        "X:1\nM:6/8\nQ:3/8=60\nK:Bb\n\"F|\" abc | def |]\n% comment |\nz",
        "X:1\nM:4/4\nno key",
    ]
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(400, generator=generator) * 4
    history = [3, 9, 9, 17, 3, 3, 250]
    sampled = []
    for recipe in opts.SAMPLING_DEFAULTS.values():
        value = penalize(logits.clone(), history, recipe["penalty"], recipe["window"]) / recipe["temperature"]
        sampled.append(truncate(torch.softmax(value.float(), -1), top_p=recipe["top_p"], top_k=recipe["top_k"]).tolist())
    result = {
        "encode": [{"text": t, "lm": lm.encode(t, add_special_tokens=False), "dit": dit.encode(t, add_special_tokens=False)}
                   for t in texts],
        "chat": [texts[0], texts[1]],
        "caption": CAPTION, "lyrics": LYRICS,
        "prompts": prompts,
        "plans": plans,
        "conditions": [
            {"language": "vi", "text": list(conditions.format_condition(condition))},
            {"language": "", "text": list(conditions.format_condition(bare))},
        ],
        "scores": [{"text": s, "complete": stages.completed_abc_prefix(s),
                    "metas": {k: str(v) for k, v in opts.score_metas(s).items()}} for s in scores],
        "sampling": {"logits": logits.tolist(), "history": history, "probabilities": sampled},
        "noise": {"seed": 0x1234567890ABCDEF, "frames": 6, "values": seeded_noise(6, 0x1234567890ABCDEF).flatten().tolist()},
    }
    Path(args.cases).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", args.cases)


def record_lm(args):
    """Prefill, then teacher-forced single steps: hidden states and logits."""
    from acemusic.backend.pytorch.lm_transformers import AceMusicFlashTransformersLM
    from acemusic.lm import contract
    from transformers import DynamicCache

    lm = AceMusicFlashTransformersLM(args.model / "lm", device="cpu", dtype="float32")
    ids = lm.encode(chat_text(contract, True)) + lm.encode("<think>\nbpm: 76\ncaption: A warm ballad")
    split = len(ids) - 6
    seen = {}
    model = lm.model.model
    hooks = [
        model.layers[index].register_forward_hook(
            lambda _m, _i, out, index=index: seen.__setitem__(index, (out[0] if isinstance(out, tuple) else out)[0].clone())
        )
        for index in (0, 3, 7, 8, 16, 31)
    ]
    cache = DynamicCache(config=lm.config)
    out = {"ids": torch.tensor(ids, dtype=torch.int32), "split": torch.tensor([split], dtype=torch.int32),
           "initial_state": lm.model.loop_injection.initial_state[:4].clone()}
    with torch.inference_mode():
        logits = lm.model(input_ids=torch.tensor([ids[:split]]), use_cache=True, logits_to_keep=1,
                          **{lm.cache_keyword: cache}).logits[0, -1]
        for index, value in seen.items():
            out[f"prefill.layer{index}"] = value
        rows = [logits]
        for token in ids[split:]:
            rows.append(lm.model(input_ids=torch.tensor([[token]]), use_cache=True, logits_to_keep=1,
                                 **{lm.cache_keyword: cache}).logits[0, -1])
        for index, value in seen.items():
            out[f"step.layer{index}"] = value
    for hook in hooks:
        hook.remove()
    out["logits"] = torch.stack(rows)
    save(args.out / "lm.safetensors", out)


def record_dit(args):
    """Text encoders, one velocity and a short solve."""
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    from acemusic.lm.conditions import Condition, format_condition

    dit = AceMusicFlashDiT(args.model / "dit", "cpu")
    for _, tower in dit.encoders.values():
        tower.float()
    for name in dit.encoders:
        embedding, tower = dit.encoders[name]
        dit.encoders[name] = (embedding.float(), tower)
    dit.model.float()
    dit.silence = dit.silence.float()
    tokens = args.out / "song.safetensors"
    if tokens.is_file():
        codes = load_file(tokens)["music_tokens"][: args.frames].tolist()
    else:
        codes = torch.randint(0, 32768, (args.frames,), generator=torch.Generator().manual_seed(3)).tolist()
    condition = dict(caption="A warm ballad", lyrics=LYRICS, duration_seconds=44.2, bpm=76, timesignature="4",
                     keyscale="G major", vocal_language="vi")
    (prompt, lyric), _ = dit._conditions(condition)
    frames = len(codes)
    noise = torch.randn(frames, 128, generator=torch.Generator().manual_seed(5))
    music = torch.tensor(codes)
    padded = frames + frames % 2
    source = dit.silence[:padded]
    music_padded = torch.cat((music, music[-1:].expand(padded - frames)))
    mask = (torch.arange(padded) < frames).long()
    value = torch.cat((noise, source[frames:]))
    seen = {}
    hooks = [
        layer.register_forward_hook(lambda _m, _i, out, index=index: seen.__setitem__(index, out[0].clone()))
        for index, layer in enumerate(dit.model.transformer.layers) if index in (0, 1, 3, 17)
    ]
    texts = format_condition(Condition(**condition))
    with torch.inference_mode():
        velocity = dit.model(value, source, mask, music_padded, torch.tensor([0.75]), prompt, lyric)
        for hook in hooks:
            hook.remove()
        latent, info = dit.generate(codes, condition, torch.empty(0, 128), steps=args.steps, full_context=True, noise=noise)
    print(info)
    save(args.out / "dit.safetensors", {
        "music_tokens": music.int(),
        "prompt_ids": dit.tokenizer(texts[0], add_special_tokens=False, return_tensors="pt").input_ids[0].int(),
        "lyric_ids": dit.tokenizer(texts[1], add_special_tokens=False, return_tensors="pt").input_ids[0].int(),
        "prompt": prompt[0], "lyric": lyric[0], "noise": noise, "velocity": velocity,
        "latent": latent, "steps": torch.tensor([args.steps], dtype=torch.int32),
        **{f"layer{index}": value for index, value in seen.items()},
    })


def record_decoder(args):
    """One short chunk's spectrum and a decode that crosses chunk seams."""
    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

    decoder = AceMusicFlashAudioDecoder(args.model / "decoder", "cpu")
    song = args.out / "song.safetensors"
    if song.is_file():
        latent = load_file(song)["latent"][:150].float()
    else:
        latent = torch.randn(150, 128, generator=torch.Generator().manual_seed(9))
    with torch.inference_mode():
        left, right = decoder.model(latent[:24].T[None])
        pcm_short = decoder.decode(latent[:24])
        pcm = decoder.decode(latent)
    save(args.out / "decoder.safetensors", {
        "latent": latent, "left": left[0].contiguous(), "right": right[0].contiguous(),
        "pcm_short": pcm_short, "pcm": pcm,
    })


def sample_song(args):
    """A whole song on --device in bfloat16, to have real tokens and to listen to."""
    import time
    import wave

    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT

    request = options(duration=args.duration, language="vi", abc=args.abc)
    saved = args.out / "song.json"
    if saved.is_file():  # the language model's part of an earlier, interrupted run
        state = json.loads(saved.read_text(encoding="utf-8"))
    else:
        state = sample_tokens(args, request)
        saved.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    codes, condition = state["music_tokens"], state["condition"]
    print(state["plan"], state["abc"] or "", sep="\n", flush=True)
    dit = AceMusicFlashDiT(args.model / "dit", args.device)
    began = time.time()
    latent, info = dit.generate(codes, condition, torch.empty(0, 128), seed=request["seed"], steps=16, full_context=True)
    print(info, time.time() - began, flush=True)
    latent = latent.cpu().float()
    save(args.out / "song.safetensors", {"music_tokens": torch.tensor(codes, dtype=torch.int32), "latent": latent})
    pcm = AceMusicFlashAudioDecoder(args.model / "decoder", "cpu").decode(latent)
    with wave.open(str(args.out / "song.wav"), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(48000)
        file.writeframes((pcm.clamp(-1, 1) * 32767).short().numpy().tobytes())
    print("wrote", args.out / "song.wav")


def sample_tokens(args, request):
    from acemusic.backend.pytorch.lm_transformers import AceMusicFlashTransformersLM

    lm = AceMusicFlashTransformersLM(args.model / "lm", device=args.device)
    state = {}

    def emit(event, **values):
        if event == "checkpoint":
            state.update(values["state"])
        elif event in ("stage_end", "warning", "retry", "metadata"):
            print(event, {k: v for k, v in values.items() if k != "condition"}, flush=True)

    lm.run({"options": request, "cancel": str(args.out / "cancel")}, emit)
    lm.close()
    del lm
    if args.device == "mps":
        torch.mps.empty_cache()
    return {name: state.get(name) for name in ("plan", "abc", "condition", "music_tokens")}


def save(path, tensors):
    save_file({name: value.contiguous().clone() for name, value in tensors.items()}, str(path))
    print("wrote", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("oracle"))
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("protocol_cases.json"))
    parser.add_argument("--stages", nargs="+", choices=("protocol", "song", "lm", "dit", "decoder"), required=True)
    parser.add_argument("--frames", type=int, default=75, help="music tokens in the DiT record")
    parser.add_argument("--steps", type=int, default=2, help="midpoint steps in the DiT record")
    parser.add_argument("--device", default="cpu", help="device of the song stage")
    parser.add_argument("--duration", type=float, default=40)
    parser.add_argument("--abc", action="store_true", help="song stage: let the model write a score first")
    parser.add_argument("--load-models", action="store_true",
                        help="confirm the stages that hold whole models: up to 39 GB, enough to freeze a 36 GB machine")
    args = parser.parse_args()
    if set(args.stages) != {"protocol"} and not args.load_models:
        parser.error("these stages load whole models into memory (up to 39 GB); add --load-models to run them")
    sys.path.insert(0, str(args.code))
    args.out.mkdir(parents=True, exist_ok=True)
    run = {"protocol": record_protocol, "song": sample_song, "lm": record_lm, "dit": record_dit, "decoder": record_decoder}
    for stage in args.stages:
        run[stage](args)


if __name__ == "__main__":
    main()
