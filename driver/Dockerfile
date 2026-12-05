FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 SDL_VIDEODRIVER=dummy PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install aiohttp==3.14.5 gymnasium==1.4.0 highway-env==1.12.2 stable-baselines3==2.9.2
COPY app.py common.py gremlins.py index.html ./
COPY assets ./assets
COPY models ./models
COPY data/breaks.jsonl ./data/breaks.jsonl
EXPOSE 8790
CMD ["python", "app.py", "models/hf_dqn_2hz"]
