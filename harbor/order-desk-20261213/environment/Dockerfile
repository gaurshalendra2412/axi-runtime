FROM python:3.12-slim

# The desk: the tool the requests arrive through, a copy of the benchmark's database code, and the request file (text only; no answers).
COPY desk/ /opt/desk/
COPY data/ /opt/desk/data/
COPY bin/desk /usr/local/bin/desk
RUN chmod +x /usr/local/bin/desk && mkdir -p /var/lib/desk /logs

WORKDIR /app
