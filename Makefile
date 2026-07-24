.PHONY: install data run test leak dashboard clean

install:      ## install dependencies
	pip install -r requirements.txt

data:         ## pull the FULL price history live from SMARD (local machine only)
	python data/ingest_smard.py

run:          ## end-to-end reproduction on real data → results/ + artifacts/
	python run_all.py

test:         ## future-blackout gate tests (the leak-can't-happen proof)
	python tests/test_information_set.py

leak:         ## permutation / capture-ceiling / deliberate-leak suite
	python backtest/leakage_tests.py

dashboard:    ## interactive Streamlit view (run `make run` first)
	streamlit run dashboard/app.py

clean:        ## remove generated artifacts (keeps the seeded price cache)
	rm -rf artifacts/*.png results/*.csv results/summary.json data/*.parquet __pycache__ */__pycache__
