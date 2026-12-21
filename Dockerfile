# Dashboard and simulator in one image.
FROM node:24-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
# git: ABIDES is installed from its repository.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY apex ./apex
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -e .
COPY configs ./configs
COPY results ./results
COPY --from=frontend /app/frontend/dist ./frontend/dist
RUN useradd --create-home apex && chown -R apex /app/results
USER apex
EXPOSE 8000
# The server listens on all interfaces inside the container.  Publish it to localhost only:
#   docker run --rm -p 127.0.0.1:8000:8000 apex
CMD ["python", "-m", "apex.backend", "--host", "0.0.0.0"]
