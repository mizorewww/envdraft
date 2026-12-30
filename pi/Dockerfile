# python:3.13-slim-bookworm from the original runs. Build context contains
# only the two npm manifests and the Linux ARM64 modules installed from them.
FROM python@sha256:e7eb637a371cde6969075753238611dfda78dc9eeea4b5790708ebf4f1addee7
WORKDIR /app
COPY node_modules /opt/pi/node_modules
ENV PATH="/opt/pi/node_modules/.bin:${PATH}" PI_SKIP_VERSION_CHECK=1 PI_CODING_AGENT_DIR=/tmp/pi
RUN pi --version
