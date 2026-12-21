# Start here
1. Install Python 3.11+ from python.org (tick "Add to PATH").
2. Windows: double-click `run.bat`. Mac/Linux: `./run.sh`. (Or: `pip install -r backend/requirements.txt` then `python run.py`.)
3. Your browser opens http://localhost:8000. Keep the black window open: closing it stops the site, which is what causes "This site can't be reached".
4. Click Create account (use any email), then Data > upload `examples/churn_demo.csv`.
5. Causal tab: treatment `late_delivery`, outcome `churn`, covariates `vip, tenure, promo_email`. Investigate tab: ask "Why is churn high?".
Expected: late_delivery is a real cause of about +0.15 churn probability; promo_email looks harmful only because of VIP customers and disappears after adjustment.
Do not open `frontend/index.html` directly: it needs the server.
