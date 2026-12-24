git clone {{repository}}
cd vivut-tts
docker build -t vivut -f docker/Dockerfile .
docker run --rm -p 8040:8040 -e VIVUT_API_KEY=mot-khoa-that-dai vivut
