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

# Let the container also run as a non-root user (docker run --user ...)
RUN mkdir -p outputs && chmod a+rwx data outputs

CMD ["python", "-m", "src.run_pipeline"]
