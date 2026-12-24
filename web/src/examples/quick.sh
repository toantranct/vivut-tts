curl 127.0.0.1:8040/v1/audio/speech \
  -d '{"model": "vivut-1.0",
       "voice": "mai-anh",
       "input": "Xin chào!"}' \
  -o chao.mp3
