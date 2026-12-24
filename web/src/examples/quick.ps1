$body = '{"model": "vivut-1.0",
  "voice": "mai-anh",
  "input": "Xin chào!"}'
Invoke-RestMethod -Method Post `
  127.0.0.1:8040/v1/audio/speech `
  -ContentType "application/json; charset=utf-8" `
  -Body $body -OutFile chao.mp3
