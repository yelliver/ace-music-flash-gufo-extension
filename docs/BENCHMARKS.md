# Benchmarks

Measured on Strix Halo (gfx1151, Radeon 8060S) with Windows 11, ROCm 10.1, and
a release build of gufo. [benchmarks.json](benchmarks.json) has the full
results, versions, and hardware details in gufo's `gufo-benchmarks/2` format.

## One song

The request is `POST /v1/audio/music` with an English description ("Warm
Vietnamese pop ballad, soft female voice, piano and strings, 76 BPM"), four
lines of Vietnamese lyrics, `language: vi`, `duration: 30`, and `seed: 7`. It
makes 750 music tokens, or 30 s of audio.

| Stage | Median of three |
| --- | ---: |
| Language model | 31.32 s |
| Acoustic model | 9.22 s |
| Audio decoder | 9.00 s |
| **Total** | **49.59 s** |

The total is 1.65 times the song's length, with a standard deviation of 0.09 s.
It is the client's time until the job is finished, polled every 100 ms, after
one discarded warm-up request. The stage times come from the job's telemetry.
All requests returned identical audio.

## Loading and memory

| Measurement | Result |
| --- | ---: |
| Loading, median of three starts | 11.61 s |
| GPU memory after loading | 10,539 MiB |
| GPU memory after the song | 12,501 MiB |

Loading ends when `/ready` returns HTTP 200; the page cache was not dropped
between starts. Memory is what the server reads from `hipMemGetInfo`, which
counts the whole device.

The extension announces its memory need to gufo when it loads: 10,356 MiB for
the loaded model and 3,044 MiB more for a default request. The second number is
calculated for a 240 s song, not measured.

## Reproduce

Build gufo with the extension as described in the [README](../README.md), start
the server, and repeat the request. The lyrics change the length of the plan,
so other lyrics give other times.
