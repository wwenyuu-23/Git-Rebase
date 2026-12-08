# EGT309 machine maintenance project: runs the training pipeline by default.
#
#   docker build -t egt309 .
#   docker run --rm -v "${PWD}/outputs:/app/outputs" egt309
#
# docker-compose.yml also uses this image for the JupyterLab development environment.
FROM python:3.11-slim

# Show progress messages immediately; do not write .pyc files
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project, including the raw dataset (see .dockerignore for what is left out)
COPY . .

# The container runs as root by default (no USER is set), on purpose: on Linux, Docker
# creates a missing ./outputs folder as root, so a fixed non-root user could not write to it.
# Opening up these two folders lets "docker run --user <uid>:<gid>" work as well.
RUN mkdir -p outputs && chmod a+rwx data outputs

CMD ["python", "-m", "src.run_pipeline"]
