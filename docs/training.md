# Train the model yourself

You need an NVIDIA card with about 16 GB, 60 GB of disk and about 15 hours. It was done on Windows 11 with an RTX 4070 Ti SUPER; Linux should work, but
nobody has tried yet.

```
pip install -e ".[train]"           # on Windows, install PyTorch with CUDA first: https://pytorch.org/get-started
python scripts/run_vi.py        # round 1: sentences, the teacher reads them, checks, alignment, training, export, evaluation
python scripts/run_round2.py    # round 2: conversation, single words, masks for mistakes of the teacher, 3.5 hours of further training
python scripts/run_moods.py --voxcpm-python ENV/python --voxcpm-model DIR    # moods; VoxCPM2 lives in an environment of its own
python -m training.export_onnx --ckpt runs/vi/moods/train/waveform/checkpoints/e2e_latest.pt --vocab runs/vi/vocab.json --out-dir runs/vi/export --prefix vivut
python scripts/pack_model.py runs/vi/export    # puts the model into the Python package
```

One thing has to be there before you start, because nobody may pass it on: the recognizer PhoWhisper medium. Ask for access at https://huggingface.co/vinai/PhoWhisper-medium,
then convert it for faster-whisper: `ct2-transformers-converter --model vinai/PhoWhisper-medium --output_dir runs/vi/asr/phowhisper-medium-ct2 --quantization float16`.

Every step can be interrupted: start the same command again and it goes on. `--steps` runs single steps; the head of each script explains them. Before the
export compare the last checkpoints of round 2 (`python -m training.vi.compare --ckpts ...`): the last one is not always the best.

Things that cost us time, so that they need not cost you any:

- **One CUDA process at a time.** Several at once crashed the driver again and again.
- **Two recognizers, two roles.** One teaches (`loss.pt`), another one judges (`judge.pt`). If the judge ever picks training data, its verdict is worth little.
  This is so for the two recognizers behind our published numbers, see [evaluation.md](evaluation.md).
- **Recognizers with a language model hide wrong tones**: they guess the word from the sentence. That is why we also use one that knows no words.
- **A recognizer of tones confuses high pitch with a tone.** Bring a cheerful voice back to its neutral height before you judge its tones.
- **Machine scores of naturalness** (UTMOS and others) agree badly with Vietnamese listeners. Use them as a hint, then listen.

The laughs, sighs and breaths (`sounds.npz`) were chosen by hand from the teacher's voices and are not made by these scripts.
Sentences from Wikipedia are CC BY-SA: whoever publishes the corpus itself has to keep that licence.
