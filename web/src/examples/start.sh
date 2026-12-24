curl http://127.0.0.1:8040/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "vivut-1.0", "voice": "mai-anh",
       "input": "Xin chào! Hôm nay bạn thế nào?"}' \
  -o chao.mp3
