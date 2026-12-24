# Headless replication image for wuuya1/SCA (ICRA 2023), CPU only.
#
#   docker build -t osrr/wuuya1__sca:demo .
#   docker run --rm osrr/wuuya1__sca:demo                     # demo
#   docker run --rm osrr/wuuya1__sca:demo python docker/sca_runner.py srvo3d circle18 100
#   docker run --rm -w /opt/sca/run_example osrr/wuuya1__sca:demo python run_sca.py
#
# pandas < 2 is needed (DataFrame.append, ExcelWriter.save), with openpyxl for the .xlsx output.
# np.bool (mamp/read_map.py) does not exist in numpy 1.24 to 1.26, so numpy is 1.23.
# open3d is only used by the interactive viewer visualization/draw_path.py and is not installed.
FROM python:3.9-slim-bookworm

ENV PYTHONPATH=/opt/sca PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONWARNINGS=ignore \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

COPY docker/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 60 -r /opt/requirements.txt

COPY . /opt/sca
RUN useradd --create-home sca && chown -R sca:sca /opt/sca
WORKDIR /opt/sca
USER sca
CMD ["python", "docker/demo.py"]
