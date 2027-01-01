# Third-party notices

## ACE Music V1 Flash

- Code: https://github.com/ACE-Music/ACE-Music-V1-Flash, Apache License 2.0.
  The prompt format, the plan and score rules, the sampling, the noise and the
  model graphs follow it, and `reference/run_official.py` runs it.
  `reference/protocol_cases.json` holds values that code returns for texts
  written for this repository.
- The audio decoder there comes from EAR_VAE2 (Eps-Acoustic-Revolution-Lab),
  Apache License 2.0.
- Weights: `ACE-Music/ACE-Music-V1-Flash` on Hugging Face, under the ACE Music
  v1 Flash Community License Agreement. They are not part of this repository.

"ACE Music": https://acemusic.ai

## Qwen3.5

The layer formulas follow Hugging Face Transformers
(https://github.com/huggingface/transformers), Apache License 2.0.

## gufo

The word splitter in `tokenizer.cpp` is adapted from the YuE2 tokenizer of
gufo (https://github.com/gufo-org/gufo). The 12-bit weight format (`packed.hpp`
and the packed kernels in `hip/kernels.hip`) and the choice of hipBLASLt plans
(`hip/planned_gemm.cpp`) follow gufo:

    MIT License

    Copyright (c) 2026 gufo contributors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
