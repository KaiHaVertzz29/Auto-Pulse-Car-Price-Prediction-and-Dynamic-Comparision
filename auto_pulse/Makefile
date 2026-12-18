PY ?= python
export PYTHONPATH := src

.PHONY: install data train train-fast test app predict docker

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -c "from autopulse.data import load_raw; print(load_raw().shape)"

train:            ## full run: 5-fold CV of new model AND original baseline (~15 min on 2 cores)
	$(PY) -m autopulse.train

train-fast:       ## skip baseline CV
	$(PY) -m autopulse.train --fast

test:
	$(PY) -m pytest -q tests

app:
	streamlit run app/streamlit_app.py

predict:
	$(PY) -m autopulse.predict --brand Toyota --grade Camry --year 2019 --mileage 45000

docker:
	docker build -t auto-pulse . && docker run -p 8501:8501 auto-pulse
