FROM python:3.12-slim-bookworm
RUN pip install --no-cache-dir aiohttp==3.10.10 uvloop==0.21.0
COPY liboqs.so.0.14.0 /opt/oqs/lib/liboqs.so.0.14.0
RUN cd /opt/oqs/lib && ln -s liboqs.so.0.14.0 liboqs.so.8 && ln -s liboqs.so.8 liboqs.so
ENV OQS_INSTALL_PATH=/opt/oqs LD_LIBRARY_PATH=/opt/oqs/lib PYTHONUNBUFFERED=1
WORKDIR /app
COPY oqs /app/oqs
COPY qpolicies.py qgw.py /app/
CMD ["python", "qgw.py"]
