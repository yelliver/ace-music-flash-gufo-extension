# ACE Music V1 Flash for gufo

A source extension for [gufo](https://github.com/gufo-org/gufo) that turns a
description and lyrics into a complete song with vocals in 48 kHz stereo. It runs
[ACE Music](https://acemusic.ai) V1 Flash
([weights](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)) on AMD Strix
Halo.

This is not the ACE-Step 1.5 model that the `ace_step` extension serves.

## Requirements

- AMD Strix Halo (gfx1151) with Windows 11. Tested with ROCm 10.1.
- About 13 GiB of free GPU memory for a 30 s song; longer songs need more.
- 10.6 GB of disk space for the model files.
- gufo 0.46.0 or newer, built from source as its `BUILD-WINDOWS.md` describes.
  Its audio generation API is experimental and may change in any release.

## Install

From the gufo checkout, in the build environment that `vs-env.cmd` sets up:

```powershell
tools/windows/vs-env.cmd gufo extension install ace_music_flash
```

Without that environment the install stops while configuring, because it does not
find the Windows resource compiler (`rc.exe`).

To build the extension into `gufo.exe` instead, use the path of this repository:

```powershell
python tools/windows/check_extension_packages.py --extension-dir C:/src/ace-music-flash-gufo-extension
tools/windows/vs-env.cmd cmake --preset windows-release -DGUFO_EXTENSION_DIRS=C:/src/ace-music-flash-gufo-extension
tools/windows/vs-env.cmd cmake --build --preset windows-release --target gufo
```

## Use

```sh
gufo model install ace-music-v1-flash
gufo serve audio-generation --model ace-music-v1-flash
curl -s http://127.0.0.1:8080/v1/audio/music -H "Prefer: wait" \
  -H "Content-Type: application/json" -o song.wav \
  -d '{"model":"ace-music-v1-flash","prompt":"Warm pop ballad, soft female voice, piano","lyrics":"[Verse]\nChiều rơi trên mái phố xưa","language":"vi","duration":60}'
```

Write the description in English and the lyrics in the song's language, one
phrase per line.

| Field | Meaning |
| --- | --- |
| `prompt` | A description of the music; required |
| `lyrics` | Lyrics with `[Verse]`, `[Chorus]`, and similar lines; empty for an instrumental |
| `language` | A code such as `vi`; the model decides otherwise |
| `duration` | The longest song, 1 to 600 s; the song is planned for it |
| `score` | An ABC score to play instead of writing one, for example from [SheetSage2](https://github.com/yelliver/sheetsage2-gufo-extension) |
| `plan_only` | Return the score without audio |
| `steps` | Steps of the acoustic model, 1 to 100, default 16 |
| `seed` | Random by default; not comparable with the official program's seeds |
| `gufo.write_score` | `false` skips the score and goes from the plan straight to the music; default `true` |

## Performance

A 30 s song on Strix Halo (Radeon 8060S), the median of three runs:

| Stage | Time |
| --- | ---: |
| Language model | 31.3 s |
| Acoustic model | 9.2 s |
| Audio decoder | 9.0 s |
| **Total** | **49.6 s** |

That is about 1.7 times the song's length. Loading the model takes 11.6 s. See
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the method and memory use.

## Accuracy

Each part, run on the GPU, is compared with the official code:

| Part | Result |
| --- | --- |
| Prompts, plan, score, sampling, noise, token IDs | Identical |
| Language model, in FP32 | Relative error within 2e-6 |
| Acoustic model, text encoder, and audio decoder, in FP32 | Relative error within 3e-6 |
| Acoustic model and audio decoder, as used for songs | Relative error of 7e-4 to 4e-3 |

Songs are made with BF16 products in the acoustic model and FP16 convolutions
in the audio decoder, like the official program on a GPU. The language model's
weights are packed to 12 bits without loss. The same request and seed give the
same audio.

## Limitations

- The songs were checked by listening only, without a formal quality evaluation.
- Testing covered songs of 30 s. The API accepts up to 600 s, but longer songs
  have not been tested.
- The model card lists 30 languages. Wrong tones in tonal languages are a known
  limit of the weights, so listen before relying on the result.

## Differences from the official program

- A song is rendered in one piece, not streamed in windows.
- Without a language in the request or the plan, the language comes from the
  script and Vietnamese letters, not from a classifier.
- Drafters, voice or style references, and audio uploads are not supported.
- Text that spells a control token is refused.

## Development

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for tests, profiling, and
reference data.

## License

Apache 2.0; see `LICENSE` and `THIRD_PARTY_NOTICES.md`. The weights have their
own agreement: products that use them must show "ACE Music" with a link to
https://acemusic.ai, and yearly revenue above USD 500,000 or a music generation
service for others needs a separate license.
