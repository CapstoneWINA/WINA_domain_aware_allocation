FROM python:3.11.10-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HOME=/tmp XDG_CACHE_HOME=/tmp/cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.0
# Keep Arrow compatible with the NumPy 1.x evaluation environment.
RUN python -m pip install evalplus==0.3.1 numpy==1.26.4 transformers==4.50.0 \
    datasets==3.5.0 pyarrow==19.0.1 tree-sitter==0.22.3 tree-sitter-python==0.21.0 stop-sequencer==1.2.3
RUN python -m pip check \
    && python -c "import numpy as np, pyarrow as pa; from evalplus.evaluate import evaluate; assert pa.array(np.array([1, 2], dtype=np.int64)).to_pylist() == [1, 2]; print('SCORER_IMPORT_OK', np.__version__, pa.__version__)" \
    && python -m pip freeze --all > /opt/scorer-pip-freeze.txt
WORKDIR /opt/scorer
COPY patch_evalplus.py test_evalplus_oracle.py ./
RUN python patch_evalplus.py
COPY common.py score_inside.py ./
USER 10001:10001
RUN python test_evalplus_oracle.py
ENTRYPOINT ["python", "/opt/scorer/score_inside.py"]
