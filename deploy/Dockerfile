FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HOME=/tmp
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY pyproject.toml LICENSE ./
COPY lib/ lib/
COPY hooks/ hooks/
COPY skills/ml-pipeline/references/ skills/ml-pipeline/references/
COPY benchmarks/industry/requirements.txt constraints.txt
RUN python -m pip install --no-cache-dir -c constraints.txt '.[boost]'
USER 10001:10001
WORKDIR /tmp
EXPOSE 8080
HEALTHCHECK --start-period=45s --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=3)"
ENTRYPOINT ["ml-pipeline", "serve", "/study", "--host", "0.0.0.0"]
