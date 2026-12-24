curl http://127.0.0.1:8040/v1/text:synthesize \
  -H "Content-Type: application/json" \
  -d '{"input": {"text": "Xin chào!"},
       "voice": {"languageCode": "vi-VN", "name": "vi-VN-Wavenet-A"},
       "audioConfig": {"audioEncoding": "MP3", "speakingRate": 1.1}}'
