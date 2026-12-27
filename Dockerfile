# Development image for the quality gate. It is not a runtime distribution.
FROM python:3.13-slim

# LibreOffice recalculates the generated Experiment E workbook in the tests.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libreoffice-calc \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 dev \
    && mkdir /work \
    && chown dev:dev /work
USER dev
WORKDIR /work
ENV PATH=/home/dev/.local/bin:$PATH \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Dependencies are a separate layer so that source edits do not reinstall them.
COPY --chown=dev:dev pyproject.toml README.md LICENSE ./
RUN mkdir -p src/fbf/core \
    && pip install --user --no-cache-dir -e ".[dev]"

COPY --chown=dev:dev . .
