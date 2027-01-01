curl http://127.0.0.1:8040/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "vivut-pro-1.0", "voice": "gia-huy", "seed": 7,
       "input": "Họp lúc 3h, see you there!"}' \
  -o hop.mp3
