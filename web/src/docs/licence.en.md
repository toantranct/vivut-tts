---
title: Licence and credits
short: Licence
description: ViVút is licensed under Apache 2.0, which allows commercial use. List of the projects and data that ViVút uses, with the licence of each one.
---
# Licence and credits

ViVút uses the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) for its code, its models and the voices of both editions. You may use, modify and redistribute them, also commercially, as long as you keep the licence and the file `NOTICE`.

## Projects and data used {#built-on}

| Name | Licence | Role |
|---|---|---|
| [Chotu-TTS](https://github.com/KingNish24/chotu-tts) by KingNish | Apache 2.0 | The original code and model from which ViVút was developed |
| [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) v3 Turbo by Phạm Nguyễn Ngọc Bảo | Apache 2.0 | Its preset voices read the sentences of the training data and produced the clips of laughter and breath |
| [ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) 0.1.5 by ZeroWeight AI | MIT | Four of its built-in voices read the sentences from which the four voices of [ViVút Pro](/docs/pro/#origin) were learnt. ZeroTTS makes its sound with MOSS-Audio-Tokenizer-Nano by OpenMOSS (Apache 2.0) |
| [sea-g2p](https://github.com/pnnbao97/sea-g2p) by Phạm Nguyễn Ngọc Bảo | Apache 2.0 | Converts text to phonemes |
| VoxCPM2 by OpenBMB | Apache 2.0 | Model for the voices with moods during training |
| [Tatoeba](https://tatoeba.org) | CC BY 2.0 FR | Training sentences |
| Vietnamese Wikipedia | CC BY-SA 4.0 | Training sentences |
| Be Vietnam Pro, JetBrains Mono | SIL Open Font License 1.1 | Typefaces of the website |

Compared with Chotu-TTS, ViVút adds Vietnamese text processing with tones, the voices, a corrected vocoder, streaming, the SDKs, the server and the website. Some of the training sentences were written for this project.

The complete list is in the file [NOTICE]({{repository}}/blob/main/NOTICE). Thank you to the authors of these projects.

OpenAI, Google Cloud and Gemini are trademarks of their respective owners. ViVút is not affiliated with these companies.

## Responsible use {#responsible-use}

Do not use ViVút to impersonate people, to deceive, or to make mass calls to people who have not agreed to receive them.

Tell listeners that the voice is synthetic where this matters to them. Many countries have laws about this. Check the rules that apply where you use it.
